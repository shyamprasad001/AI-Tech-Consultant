"""Async HTTP client communicating exclusively with Task 1's REST API."""

from __future__ import annotations

import asyncio
import hashlib
import random
from typing import Any

import httpx
from pydantic import ValidationError

from inbox_agent.config import InboxAgentSettings, get_settings
from inbox_agent.observability import get_current_request_id
from inbox_agent.schemas import (
    KnowledgeEscalationInfo,
    KnowledgeImageRef,
    KnowledgeQueryResult,
    KnowledgeSourceCitation,
)

RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})


def _retry_backoff_seconds(attempt: int) -> float:
    base = min(0.1 * (2**attempt), 2.0)
    return base + random.uniform(0.0, 0.05)


def _outbound_headers(
    *,
    request_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    resolved_req_id = request_id or get_current_request_id()
    if resolved_req_id:
        headers["X-Request-ID"] = resolved_req_id
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    return headers


class AsyncKnowledgeBrainClient:
    """Typed async HTTP client for Task 1 Knowledge Brain endpoints."""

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
        settings: InboxAgentSettings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> AsyncKnowledgeBrainClient:
        cfg = settings or get_settings()
        return cls(
            base_url=cfg.task1_base_url or f"http://{cfg.task1_host}:{cfg.task1_port}",
            timeout_seconds=cfg.task1_timeout_seconds,
            max_retries=cfg.task1_max_retries,
            transport=transport,
        )

    async def __aenter__(self) -> AsyncKnowledgeBrainClient:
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
        """Return True when Task 1 GET /health responds 200 with status 'ok'."""
        client = self._ensure_client()
        try:
            response = await client.get(
                "/health",
                headers=_outbound_headers(request_id=request_id),
            )
            if response.status_code != 200:
                return False
            data = response.json()
            return data.get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    async def query(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        top_k: int = 5,
        include_images: bool = True,
        metadata_filters: dict[str, str] | None = None,
        request_id: str | None = None,
    ) -> KnowledgeQueryResult:
        """Call Task 1 POST /query over HTTP, returning explicit unavailability on errors."""
        payload: dict[str, Any] = {
            "query": question,
            "conversation_id": conversation_id,
            "top_k": top_k,
            "include_images": include_images,
            "metadata_filters": metadata_filters or {},
        }
        headers = _outbound_headers(request_id=request_id)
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
                return self._unavailable_result(question, last_error)
            except httpx.HTTPError as exc:
                last_error = f"Knowledge service unavailable (transport error): {exc}"
                if attempt < self.max_retries:
                    await asyncio.sleep(_retry_backoff_seconds(attempt))
                    continue
                return self._unavailable_result(question, last_error)

            if response.status_code in RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                last_error = f"Knowledge service unavailable (HTTP {response.status_code})"
                await asyncio.sleep(_retry_backoff_seconds(attempt))
                continue

            if response.status_code >= 400:
                return self._unavailable_result(
                    question,
                    f"Knowledge service unavailable (HTTP {response.status_code}): {response.text[:200]}",
                )

            try:
                raw = response.json()
                citations = [
                    KnowledgeSourceCitation.model_validate(c)
                    for c in (raw.get("citations") or [])
                ]
                images = [
                    KnowledgeImageRef.model_validate(img)
                    for img in (raw.get("image_references") or [])
                ]
                esc_raw = raw.get("escalation")
                escalation = (
                    KnowledgeEscalationInfo.model_validate(esc_raw)
                    if isinstance(esc_raw, dict)
                    else None
                )
                return KnowledgeQueryResult(
                    available=True,
                    query=str(raw.get("query") or question),
                    answer=str(raw.get("answer") or ""),
                    grounded=bool(raw.get("grounded", False)),
                    confidence=float(raw.get("confidence", 0.0)),
                    citations=citations,
                    image_references=images,
                    insufficient_evidence=bool(raw.get("insufficient_evidence", True)),
                    insufficiency_reason=raw.get("insufficiency_reason"),
                    needs_human=bool(raw.get("needs_human", True)),
                    escalation=escalation,
                )
            except (ValueError, TypeError, ValidationError) as exc:
                return self._unavailable_result(
                    question,
                    f"Knowledge Brain returned invalid JSON payload: {exc}",
                )

        return self._unavailable_result(question, last_error or "Knowledge Brain unavailable")

    async def create_escalation(
        self,
        *,
        query: str,
        reason: str,
        priority: str = "medium",
        conversation_id: str | None = None,
        requester_email: str | None = None,
        context_summary: str | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> str | None:
        """Forward an escalation ticket to Task 1 POST /escalations over HTTP; returns ID or None."""
        client = self._ensure_client()
        idem = idempotency_key or (
            "t2-esc-"
            + hashlib.sha256(f"{conversation_id or ''}:{query}:{reason}".encode("utf-8")).hexdigest()[:16]
        )
        headers = _outbound_headers(request_id=request_id, idempotency_key=idem)
        payload = {
            "query": query,
            "reason": reason,
            "priority": priority,
            "conversation_id": conversation_id,
            "requester_email": requester_email,
            "context_summary": context_summary,
        }
        try:
            response = await client.post("/escalations", json=payload, headers=headers)
            if response.status_code >= 400:
                return None
            data = response.json()
            esc_id = data.get("escalation_id")
            return str(esc_id) if esc_id else None
        except (httpx.HTTPError, ValueError):
            return None

    @staticmethod
    def _unavailable_result(question: str, error_detail: str) -> KnowledgeQueryResult:
        return KnowledgeQueryResult(
            available=False,
            query=question,
            answer="",
            grounded=False,
            confidence=0.0,
            citations=[],
            image_references=[],
            insufficient_evidence=True,
            insufficiency_reason="knowledge_brain_unavailable",
            needs_human=True,
            escalation=None,
            error_detail=error_detail,
        )
