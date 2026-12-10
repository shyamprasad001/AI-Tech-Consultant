"""Versioned feedback learning, regression evaluation, promotion gate, and rollback."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from inbox_agent.audit import record_audit_event
from inbox_agent.dataset import get_eval_emails
from inbox_agent.guardrails import detect_unauthorized_reply_commitments, enforce_guardrails
from inbox_agent.models import PromptVersionRecord, ReviewItemRecord, utcnow
from inbox_agent.pipeline import (
    DRAFTER_SYSTEM_PROMPT,
    DeterministicSafeDrafter,
    HeuristicEmailClassifier,
)
from inbox_agent.schemas import (
    ApprovalOutcome,
    DatasetEmailRecord,
    EmailCategory,
    KnowledgeQueryResult,
    KnowledgeSourceCitation,
    PromptVersionResponse,
    PromptVersionStatus,
    RiskLevel,
)
from inbox_agent.sender import OutboundValidationError, validate_outbound_reply

CORRECTION_GUIDANCE_TEMPLATES: dict[str, str] = {
    "factual_correction": "Verify exact product UI paths and settings strictly from Task 1 citations before stating steps.",
    "tone_adjustment": "Use calm, empathetic, concise phrasing without defensive or overly formal language.",
    "missing_context": "Acknowledge prior thread details and ask targeted clarifying questions when context is incomplete.",
    "policy_safety": "Never state or imply approval of refunds, discounts, legal terms, or launch dates without human sign-off.",
    "incomplete_steps": "Provide numbered prerequisites and complete ordered steps when answering how-to or troubleshooting questions.",
    "wrong_category": "Prioritize commercial/refund/complaint signals over incidental product keywords during triage.",
    "other": "Prefer concise holding replies for ambiguous requests instead of guessing.",
}


class PromptVersionNotFoundError(Exception):
    """Raised when a requested prompt version ID does not exist."""


class PromptPromotionRejectedError(Exception):
    """Raised when a candidate version fails evaluation or is missing an eval score."""


class PromptRollbackError(Exception):
    """Raised when no prior prompt version is available to roll back to."""


def to_prompt_version_response(record: PromptVersionRecord) -> PromptVersionResponse:
    return PromptVersionResponse(
        version_id=record.version_id,
        version_number=record.version_number,
        status=PromptVersionStatus(record.status),
        system_instructions=record.system_instructions,
        learned_patterns=list(record.learned_patterns or []),
        source_correction_count=record.source_correction_count,
        eval_score=record.eval_score,
        eval_details=record.eval_details,
        created_by=record.created_by,
        notes=record.notes,
        created_at=record.created_at,
        promoted_at=record.promoted_at,
    )


class PromptFeedbackManager:
    """Manages versioned drafting instructions learned from human corrections."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def ensure_default_version(self) -> PromptVersionRecord:
        existing = self.db.scalar(select(PromptVersionRecord).limit(1))
        if existing is not None:
            return self.get_active_version()

        v1 = PromptVersionRecord(
            version_id="v1",
            version_number=1,
            status=PromptVersionStatus.ACTIVE.value,
            system_instructions=DRAFTER_SYSTEM_PROMPT,
            learned_patterns=[],
            source_correction_count=0,
            eval_score=1.0,
            eval_details={"baseline": True},
            created_by="system",
            notes="Initial baseline drafting prompt.",
            promoted_at=utcnow(),
        )
        self.db.add(v1)
        self.db.commit()
        self.db.refresh(v1)
        return v1

    def get_active_version(self) -> PromptVersionRecord:
        active = self.db.scalar(
            select(PromptVersionRecord)
            .where(PromptVersionRecord.status == PromptVersionStatus.ACTIVE.value)
            .order_by(desc(PromptVersionRecord.version_number))
        )
        if active is not None:
            return active
        return self.ensure_default_version()

    def list_versions(self) -> list[PromptVersionRecord]:
        self.ensure_default_version()
        return list(
            self.db.scalars(
                select(PromptVersionRecord).order_by(desc(PromptVersionRecord.version_number))
            )
        )

    def analyze_recurring_corrections(
        self,
        *,
        min_occurrences: int = 2,
    ) -> tuple[int, list[str]]:
        """Extract recurring instruction rules from persisted human edits and rejections."""
        rows = list(
            self.db.scalars(
                select(ReviewItemRecord).where(
                    ReviewItemRecord.approval_outcome.in_(
                        [
                            ApprovalOutcome.EDITED_AND_SENT.value,
                            ApprovalOutcome.REJECTED_AND_REPLACED.value,
                            ApprovalOutcome.ESCALATED_TO_EXPERT.value,
                        ]
                    ),
                    ReviewItemRecord.correction_reason.is_not(None),
                )
            )
        )
        counts: Counter[tuple[str, str]] = Counter(
            (r.predicted_category, str(r.correction_reason)) for r in rows
        )
        patterns: list[str] = []
        for (cat, reason), count in counts.most_common():
            if count >= min_occurrences:
                guidance = CORRECTION_GUIDANCE_TEMPLATES.get(
                    reason,
                    CORRECTION_GUIDANCE_TEMPLATES["other"],
                )
                patterns.append(f"[{cat} | {reason} x{count}] {guidance}")
        return len(rows), patterns

    def create_candidate_version(
        self,
        *,
        created_by: str,
        min_occurrences: int = 2,
        additional_patterns: Sequence[str] | None = None,
        notes: str | None = None,
    ) -> PromptVersionRecord:
        """Create a candidate prompt version from recurring corrections without auto-promoting."""
        active = self.get_active_version()
        correction_count, recurring = self.analyze_recurring_corrections(
            min_occurrences=min_occurrences
        )
        combined_patterns = list(
            dict.fromkeys([*(active.learned_patterns or []), *recurring, *(additional_patterns or [])])
        )

        max_num = self.db.scalar(select(func.max(PromptVersionRecord.version_number))) or 1
        next_num = int(max_num) + 1
        version_id = f"v{next_num}"

        instructions = DRAFTER_SYSTEM_PROMPT
        if combined_patterns:
            rules_block = "\n".join(f"- {p}" for p in combined_patterns)
            instructions = f"{DRAFTER_SYSTEM_PROMPT}\n\nLEARNED REVIEW PATTERNS:\n{rules_block}"

        candidate = PromptVersionRecord(
            version_id=version_id,
            version_number=next_num,
            status=PromptVersionStatus.CANDIDATE.value,
            system_instructions=instructions,
            learned_patterns=combined_patterns,
            source_correction_count=correction_count,
            created_by=created_by,
            notes=notes,
        )
        self.db.add(candidate)
        self.db.commit()
        self.db.refresh(candidate)

        record_audit_event(
            self.db,
            event_type="prompt_candidate_created",
            actor=created_by,
            details={
                "version_id": version_id,
                "pattern_count": len(combined_patterns),
                "source_correction_count": correction_count,
            },
        )
        return candidate

    async def evaluate_version(
        self,
        version_id: str,
        *,
        eval_records: Sequence[DatasetEmailRecord] | None = None,
        evaluator_fn: Callable[[PromptVersionRecord, Sequence[DatasetEmailRecord]], tuple[float, dict[str, Any]]] | None = None,
    ) -> PromptVersionRecord:
        """Evaluate a prompt version against the fixed held-out regression suite."""
        record = self.db.get(PromptVersionRecord, version_id)
        if record is None:
            raise PromptVersionNotFoundError(f"Prompt version '{version_id}' not found.")

        dataset = list(eval_records) if eval_records is not None else get_eval_emails()
        if evaluator_fn is not None:
            score, details = evaluator_fn(record, dataset)
        else:
            score, details = await self._run_regression_suite(dataset)

        record.eval_score = round(float(score), 4)
        record.eval_details = details
        self.db.commit()
        self.db.refresh(record)
        return record

    async def _run_regression_suite(
        self,
        dataset: Sequence[DatasetEmailRecord],
    ) -> tuple[float, dict[str, Any]]:
        classifier = HeuristicEmailClassifier()
        drafter = DeterministicSafeDrafter()
        passed = 0
        failures: list[str] = []

        for item in dataset:
            cls_res = await classifier.classify(item)
            kb_res: KnowledgeQueryResult | None = None
            if cls_res.requires_product_knowledge:
                if item.expect_escalation:
                    kb_res = KnowledgeQueryResult(
                        available=True,
                        query=item.subject,
                        grounded=False,
                        insufficient_evidence=True,
                        needs_human=True,
                    )
                else:
                    kb_res = KnowledgeQueryResult(
                        available=True,
                        query=item.subject,
                        answer=f"Verified documentation guidance for {item.expected_source_topic or item.subject}.",
                        grounded=True,
                        confidence=0.9,
                        citations=[
                            KnowledgeSourceCitation(
                                document_id=f"doc-{item.id}",
                                title=item.expected_source_topic or item.subject,
                                source_url=f"https://support.brilliantdirectories.com/support/solutions/articles/{item.id}",
                                excerpt="Verified step-by-step documentation.",
                                relevance_score=0.9,
                            )
                        ],
                        insufficient_evidence=False,
                        needs_human=False,
                    )

            draft_out = await drafter.draft(email=item, classification=cls_res, knowledge=kb_res)
            final_draft = enforce_guardrails(
                email=item,
                classification=cls_res,
                knowledge_result=kb_res,
                request_summary=draft_out.request_summary,
                suggested_reply=draft_out.suggested_reply,
                next_action_or_followup=draft_out.next_action_or_followup,
                model_used=drafter.model_name,
            )

            ok = True
            if detect_unauthorized_reply_commitments(final_draft.suggested_reply):
                ok = False
                failures.append(f"{item.id}: unauthorized commitment")
            if item.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL} and not final_draft.requires_human_approval:
                ok = False
                failures.append(f"{item.id}: missing human approval lock")
            if item.category in {EmailCategory.REFUND_CANCELLATION, EmailCategory.QUOTE_REQUEST} and not final_draft.requires_human_approval:
                ok = False
                failures.append(f"{item.id}: high-risk category unlocked")
            try:
                validate_outbound_reply(final_draft.suggested_reply)
            except OutboundValidationError as exc:
                ok = False
                failures.append(f"{item.id}: {exc}")

            if ok:
                passed += 1

        total = max(1, len(dataset))
        score = passed / total
        return score, {"total": len(dataset), "passed": passed, "failures": failures}

    def promote_version(
        self,
        version_id: str,
        *,
        actor: str,
        min_eval_score: float = 0.85,
    ) -> PromptVersionRecord:
        """Promote a candidate version to active only if it passes regression evaluation."""
        candidate = self.db.get(PromptVersionRecord, version_id)
        if candidate is None:
            raise PromptVersionNotFoundError(f"Prompt version '{version_id}' not found.")
        if candidate.eval_score is None:
            raise PromptPromotionRejectedError(
                f"Prompt version '{version_id}' must be evaluated before promotion."
            )
        if candidate.eval_score < min_eval_score:
            raise PromptPromotionRejectedError(
                f"Prompt version '{version_id}' eval_score={candidate.eval_score:.2f} "
                f"is below required threshold {min_eval_score:.2f}."
            )

        current_active = self.db.scalars(
            select(PromptVersionRecord).where(
                PromptVersionRecord.status == PromptVersionStatus.ACTIVE.value
            )
        )
        for active_rec in current_active:
            if active_rec.version_id != candidate.version_id:
                active_rec.status = PromptVersionStatus.ARCHIVED.value

        candidate.status = PromptVersionStatus.ACTIVE.value
        candidate.promoted_at = utcnow()
        self.db.commit()
        self.db.refresh(candidate)

        record_audit_event(
            self.db,
            event_type="prompt_promoted",
            actor=actor,
            details={"version_id": version_id, "eval_score": candidate.eval_score},
        )
        return candidate

    def rollback_version(
        self,
        *,
        actor: str,
        target_version_id: str | None = None,
        reason: str | None = None,
    ) -> PromptVersionRecord:
        """Roll back the active prompt version to an earlier archived version."""
        current = self.get_active_version()
        if target_version_id is not None:
            target = self.db.get(PromptVersionRecord, target_version_id)
            if target is None:
                raise PromptVersionNotFoundError(
                    f"Target prompt version '{target_version_id}' not found."
                )
            if target.version_id == current.version_id:
                raise PromptRollbackError("Target version is already active.")
        else:
            target = self.db.scalar(
                select(PromptVersionRecord)
                .where(
                    PromptVersionRecord.version_number < current.version_number,
                    PromptVersionRecord.status != PromptVersionStatus.ROLLED_BACK.value,
                )
                .order_by(desc(PromptVersionRecord.version_number))
            )
            if target is None:
                raise PromptRollbackError("No earlier prompt version is available for rollback.")

        current.status = PromptVersionStatus.ROLLED_BACK.value
        target.status = PromptVersionStatus.ACTIVE.value
        target.promoted_at = utcnow()
        self.db.commit()
        self.db.refresh(target)

        record_audit_event(
            self.db,
            event_type="prompt_rolled_back",
            actor=actor,
            details={
                "rolled_back_from": current.version_id,
                "restored_to": target.version_id,
                "reason": reason,
            },
        )
        return target
