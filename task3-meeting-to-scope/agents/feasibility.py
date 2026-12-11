"""Product feasibility verification against Task 1 Knowledge Brain over HTTP."""

from __future__ import annotations

import asyncio
from collections import Counter
import random
import re
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field, ValidationError

from agents.extractor import ClaudeScopeClient
from app.config import MeetingScopeSettings, get_settings
from app.observability import get_current_request_id
from app.schemas import (
    ExtractedRequirement,
    FeasibilityCategory,
    FeasibilityCitation,
    FeasibilityImageRef,
    FeasibilityReport,
    ProjectScopeView,
    RequirementFeasibility,
    RequirementStatus,
)

RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})


def _retry_backoff_seconds(attempt: int) -> float:
    base = min(0.1 * (2**attempt), 2.0)
    return base + random.uniform(0.0, 0.05)


def _outbound_headers(request_id: str | None = None) -> dict[str, str]:
    resolved = request_id or get_current_request_id()
    return {"X-Request-ID": resolved} if resolved else {}

FEASIBILITY_SYSTEM_PROMPT = """You are an AI technical consultant classifying product feasibility using ONLY verified Task 1 Knowledge Brain evidence.

Classify the requirement into EXACTLY ONE category:
- "existing_configuration": directly supported by built-in settings/configuration/add-ons in the evidence.
- "existing_feature_with_limitation": partially supported or documented with explicit caveats/constraints/add-on limits.
- "potential_custom_development": documented evidence shows custom code/API/integration is required, or bespoke external integration.
- "needs_clarification": evidence is insufficient or ambiguous; never treat missing evidence as proof a feature does not exist without flagging expert investigation.

Return ONLY valid JSON:
{
  "classification": "existing_configuration | existing_feature_with_limitation | potential_custom_development | needs_clarification",
  "rationale": "concise evidence-backed explanation",
  "limitations_noted": ["any documented caveats or constraints"],
  "requires_expert_verification": true or false,
  "verification_note": null or "specific clarification needed"
}"""


class Task1QueryOutcome(BaseModel):
    """Normalized DTO mirroring Task 1 POST /query HTTP JSON response."""

    available: bool = True
    query: str
    answer: str = ""
    grounded: bool = False
    citations: list[FeasibilityCitation] = Field(default_factory=list)
    image_references: list[FeasibilityImageRef] = Field(default_factory=list)
    insufficient_evidence: bool = True
    insufficiency_reason: str | None = None
    error_detail: str | None = None


class ClaudeFeasibilityJSON(BaseModel):
    """Validated JSON returned by Claude for a single requirement feasibility decision."""

    classification: FeasibilityCategory
    rationale: str = Field(..., min_length=1)
    limitations_noted: list[str] = Field(default_factory=list)
    requires_expert_verification: bool = False
    verification_note: str | None = None


@runtime_checkable
class FeasibilityClassifierProtocol(Protocol):
    """Protocol for classifying a requirement given Task 1 HTTP outcome."""

    model_name: str

    async def classify(
        self,
        requirement: ExtractedRequirement,
        task1_outcome: Task1QueryOutcome,
    ) -> RequirementFeasibility:
        ...


class AsyncTask1FeasibilityClient:
    """Decoupled async HTTP client calling Task 1 Knowledge Brain endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8001",
        timeout_seconds: float = 15.0,
        max_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_settings(
        cls,
        settings: MeetingScopeSettings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> AsyncTask1FeasibilityClient:
        cfg = settings or get_settings()
        return cls(
            base_url=cfg.task1_base_url or f"http://{cfg.task1_host}:{cfg.task1_port}",
            timeout_seconds=cfg.task1_timeout_seconds,
            max_retries=cfg.task1_max_retries,
            transport=transport,
        )

    async def __aenter__(self) -> AsyncTask1FeasibilityClient:
        self._ensure_client()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def check_health(self, *, request_id: str | None = None) -> bool:
        client = self._ensure_client()
        try:
            resp = await client.get("/health", headers=_outbound_headers(request_id))
            return resp.status_code == 200 and resp.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    async def query(
        self,
        question: str,
        *,
        top_k: int = 5,
        request_id: str | None = None,
    ) -> Task1QueryOutcome:
        payload: dict[str, Any] = {
            "query": question,
            "top_k": top_k,
            "include_images": True,
        }
        headers = _outbound_headers(request_id)
        client = self._ensure_client()
        last_error: str | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post("/query", json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = f"Knowledge service unavailable (timeout): {exc}"
                if attempt < self.max_retries:
                    await asyncio.sleep(_retry_backoff_seconds(attempt))
                    continue
                return self._unavailable(question, last_error)
            except httpx.HTTPError as exc:
                last_error = f"Knowledge service unavailable (transport error): {exc}"
                if attempt < self.max_retries:
                    await asyncio.sleep(_retry_backoff_seconds(attempt))
                    continue
                return self._unavailable(question, last_error)

            if response.status_code in RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                last_error = f"Knowledge service unavailable (HTTP {response.status_code})"
                await asyncio.sleep(_retry_backoff_seconds(attempt))
                continue

            if response.status_code >= 400:
                return self._unavailable(
                    question,
                    f"Knowledge service unavailable (HTTP {response.status_code}): {response.text[:200]}",
                )

            try:
                raw = response.json()
                citations = [
                    FeasibilityCitation.model_validate(c)
                    for c in (raw.get("citations") or [])
                ]
                images = [
                    FeasibilityImageRef.model_validate(img)
                    for img in (raw.get("image_references") or [])
                ]
                return Task1QueryOutcome(
                    available=True,
                    query=str(raw.get("query") or question),
                    answer=str(raw.get("answer") or ""),
                    grounded=bool(raw.get("grounded", False)),
                    citations=citations,
                    image_references=images,
                    insufficient_evidence=bool(raw.get("insufficient_evidence", True)),
                    insufficiency_reason=raw.get("insufficiency_reason"),
                )
            except (ValueError, TypeError, ValidationError) as exc:
                return self._unavailable(question, f"Invalid Task 1 JSON response: {exc}")

        return self._unavailable(question, last_error or "Task 1 unavailable")

    @staticmethod
    def _unavailable(question: str, detail: str) -> Task1QueryOutcome:
        return Task1QueryOutcome(
            available=False,
            query=question,
            grounded=False,
            insufficient_evidence=True,
            insufficiency_reason="task1_unavailable",
            error_detail=detail,
        )


def _has_explicit_custom_signal(req: ExtractedRequirement) -> bool:
    combined = f"{req.description} {' '.join(req.dependencies)}".lower()
    return bool(
        re.search(
            r"\b(shipflow|stripe\s+connect|paypal\s+commerce|saml\s+2\.0|okta|hubspot|wordpress|custom\s+(?:workflow|integration|checkout|build)|external\s+(?:rest|webhook|api))\b",
            combined,
        )
    )


class DeterministicFeasibilityClassifier:
    """Offline/deterministic feasibility classifier enforcing missing-evidence safety."""

    def __init__(self, model_name: str = "deterministic-feasibility-classifier") -> None:
        self.model_name = model_name

    async def classify(
        self,
        requirement: ExtractedRequirement,
        task1_outcome: Task1QueryOutcome,
    ) -> RequirementFeasibility:
        if not task1_outcome.available:
            return RequirementFeasibility(
                requirement_id=requirement.requirement_id,
                requirement_description=requirement.description,
                classification=FeasibilityCategory.NEEDS_CLARIFICATION,
                rationale=(
                    "Knowledge service unavailable: Task 1 Knowledge Brain was unreachable; "
                    "cannot verify platform capability without fabricating product behavior."
                ),
                task1_available=False,
                task1_grounded=False,
                requires_expert_verification=True,
                verification_note="Retry Task 1 lookup or confirm with product specialist.",
                error_detail=task1_outcome.error_detail,
            )

        # Missing retrieval hit -> never treat as proof feature doesn't exist without flagging!
        if (
            task1_outcome.insufficient_evidence
            or not task1_outcome.grounded
            or not task1_outcome.citations
        ):
            if _has_explicit_custom_signal(requirement) and requirement.status == RequirementStatus.CONFIRMED:
                return RequirementFeasibility(
                    requirement_id=requirement.requirement_id,
                    requirement_description=requirement.description,
                    classification=FeasibilityCategory.POTENTIAL_CUSTOM_DEVELOPMENT,
                    rationale=(
                        "No built-in capability documented in Task 1 for this external/custom "
                        "integration; flagged for expert verification before committing custom scope."
                    ),
                    task1_available=True,
                    task1_grounded=False,
                    task1_answer=task1_outcome.answer,
                    requires_expert_verification=True,
                    verification_note=(
                        "No Task 1 retrieval hit found; confirm with product expert that no "
                        "native add-on or setting covers this before custom development."
                    ),
                )

            return RequirementFeasibility(
                requirement_id=requirement.requirement_id,
                requirement_description=requirement.description,
                classification=FeasibilityCategory.NEEDS_CLARIFICATION,
                rationale=(
                    "Task 1 returned insufficient evidence. Missing retrieval hits do not prove "
                    "a capability is absent; requires human/expert investigation."
                ),
                task1_available=True,
                task1_grounded=False,
                task1_answer=task1_outcome.answer,
                requires_expert_verification=True,
                verification_note=(
                    f"Clarify requirement status ({requirement.status.value}) and verify against "
                    "product documentation with a specialist."
                ),
            )

        # Task 1 returned grounded evidence + citations
        answer_lower = f"{task1_outcome.answer} {' '.join(c.excerpt for c in task1_outcome.citations)}".lower()

        if re.search(
            r"\b(not\s+supported|not\s+natively\s+supported|no\s+built-in|requires\s+custom|must\s+be\s+custom\s+built|via\s+custom\s+api)\b",
            answer_lower,
        ):
            return RequirementFeasibility(
                requirement_id=requirement.requirement_id,
                requirement_description=requirement.description,
                classification=FeasibilityCategory.POTENTIAL_CUSTOM_DEVELOPMENT,
                rationale="Documented Task 1 evidence indicates custom development/integration is required.",
                task1_available=True,
                task1_grounded=True,
                task1_answer=task1_outcome.answer,
                citations=task1_outcome.citations,
                image_references=task1_outcome.image_references,
                requires_expert_verification=requirement.status != RequirementStatus.CONFIRMED,
            )

        if re.search(
            r"\b(limitation|caveat|partially|only\s+supports|does\s+not\s+(?:support|allow|include)|requires\s+add-on|add-on\s+required|maximum|limit\s+of|however)\b",
            answer_lower,
        ):
            return RequirementFeasibility(
                requirement_id=requirement.requirement_id,
                requirement_description=requirement.description,
                classification=FeasibilityCategory.EXISTING_FEATURE_WITH_LIMITATION,
                rationale="Supported in Task 1 documentation with noted constraints or add-on caveats.",
                task1_available=True,
                task1_grounded=True,
                task1_answer=task1_outcome.answer,
                citations=task1_outcome.citations,
                image_references=task1_outcome.image_references,
                limitations_noted=[task1_outcome.answer],
                requires_expert_verification=requirement.status != RequirementStatus.CONFIRMED,
            )

        return RequirementFeasibility(
            requirement_id=requirement.requirement_id,
            requirement_description=requirement.description,
            classification=FeasibilityCategory.EXISTING_CONFIGURATION,
            rationale="Directly supported via documented built-in platform settings/configuration.",
            task1_available=True,
            task1_grounded=True,
            task1_answer=task1_outcome.answer,
            citations=task1_outcome.citations,
            image_references=task1_outcome.image_references,
            requires_expert_verification=requirement.status != RequirementStatus.CONFIRMED,
        )


class ClaudeFeasibilityClassifier:
    """Claude-backed feasibility classifier grounded in Task 1 HTTP evidence."""

    def __init__(self, client: ClaudeScopeClient) -> None:
        self.client = client
        self.model_name = client.model_name
        self._fallback = DeterministicFeasibilityClassifier(model_name=client.model_name)

    async def classify(
        self,
        requirement: ExtractedRequirement,
        task1_outcome: Task1QueryOutcome,
    ) -> RequirementFeasibility:
        # Never call LLM to guess when Task 1 was unavailable or returned no citations
        if (
            not task1_outcome.available
            or task1_outcome.insufficient_evidence
            or not task1_outcome.grounded
            or not task1_outcome.citations
        ):
            return await self._fallback.classify(requirement, task1_outcome)

        citations_text = "\n".join(
            f"- [{c.document_id}] {c.title} ({c.source_url or 'no-url'}): {c.excerpt}"
            for c in task1_outcome.citations
        )
        prompt = (
            f"Requirement ID: {requirement.requirement_id}\n"
            f"Status: {requirement.status.value} | Priority: {requirement.priority.value} | "
            f"Inferred: {requirement.is_inferred}\n"
            f"Description: {requirement.description}\n\n"
            f"Task 1 Grounded Answer: {task1_outcome.answer}\n"
            f"Citations:\n{citations_text}"
        )
        raw = await self.client.extract_json(
            system_prompt=FEASIBILITY_SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        parsed = ClaudeFeasibilityJSON.model_validate(raw)

        # Enforce clarification/expert verification flag if requirement itself is unclear/disputed
        requires_verif = parsed.requires_expert_verification or (
            requirement.status in {RequirementStatus.UNCLEAR, RequirementStatus.DISPUTED}
        )
        return RequirementFeasibility(
            requirement_id=requirement.requirement_id,
            requirement_description=requirement.description,
            classification=parsed.classification,
            rationale=parsed.rationale,
            task1_available=True,
            task1_grounded=True,
            task1_answer=task1_outcome.answer,
            citations=task1_outcome.citations,
            image_references=task1_outcome.image_references,
            limitations_noted=parsed.limitations_noted,
            requires_expert_verification=requires_verif,
            verification_note=parsed.verification_note,
        )


class FeasibilityChecker:
    """Runs Task 1 HTTP feasibility checks across all active requirements in a ProjectScopeView."""

    def __init__(
        self,
        *,
        task1_client: AsyncTask1FeasibilityClient,
        classifier: FeasibilityClassifierProtocol,
    ) -> None:
        self.task1_client = task1_client
        self.classifier = classifier

    async def check_project(self, project_view: ProjectScopeView) -> FeasibilityReport:
        active_reqs = [
            req
            for req in project_view.requirements
            if req.status != RequirementStatus.DROPPED
        ]
        reachable = await self.task1_client.check_health()

        async def _check_one(req: ExtractedRequirement) -> RequirementFeasibility:
            query_text = f"Does the platform support this capability and what are its limitations: {req.description}"
            outcome = await self.task1_client.query(query_text[:1000], top_k=5)
            return await self.classifier.classify(req, outcome)

        items = list(await asyncio.gather(*(_check_one(req) for req in active_reqs)))
        counts = Counter(item.classification.value for item in items)
        any_available = reachable or any(item.task1_available for item in items)

        return FeasibilityReport(
            project_id=project_view.project_id,
            task1_reachable=any_available,
            items=items,
            counts_by_category=dict(counts),
            model_used=self.classifier.model_name,
        )
