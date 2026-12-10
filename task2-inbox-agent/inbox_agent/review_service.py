"""Async human review workflow, autonomy gating, and controlled simulated sending."""

from __future__ import annotations

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from inbox_agent.audit import record_audit_event, redact_email_address
from inbox_agent.autonomy import AutonomyPolicyEngine, is_draft_unedited
from inbox_agent.config import InboxAgentSettings, get_settings
from inbox_agent.feedback import PromptFeedbackManager
from inbox_agent.guardrails import detect_unauthorized_reply_commitments
from inbox_agent.models import OutboundSendLogRecord, ReviewItemRecord, utcnow
from inbox_agent.pipeline import InboxAgentPipeline
from inbox_agent.schemas import (
    ApprovalOutcome,
    CorrectionReason,
    DraftSource,
    EmailCategory,
    IncomingEmail,
    IngestEmailResponse,
    OutboundSendResponse,
    ReviewActionRequest,
    ReviewActionType,
    ReviewItemResponse,
    RiskLevel,
    UrgencyLevel,
)
from inbox_agent.sender import (
    DuplicateSendError,
    OutboundValidationError,
    SimulatedEmailTransport,
)


class ReviewNotFoundError(Exception):
    """Raised when a review_id does not exist."""


class ReviewAlreadyFinalizedError(Exception):
    """Raised when a review item has already been finalized or sent."""


class ReviewValidationError(Exception):
    """Raised when a review action payload violates policy or required fields."""


class Task1UnavailableApprovalError(Exception):
    """Raised when attempting approve_as_is on a draft blocked by Task 1 unavailability."""


def to_review_response(record: ReviewItemRecord) -> ReviewItemResponse:
    return ReviewItemResponse(
        review_id=record.review_id,
        email_id=record.email_id,
        idempotency_key=record.idempotency_key,
        sender_email_redacted=record.sender_email_redacted,
        sender_name=record.sender_name,
        account_id=record.account_id,
        thread_id=record.thread_id,
        subject=record.subject,
        body=record.body,
        predicted_category=EmailCategory(record.predicted_category),
        predicted_urgency=UrgencyLevel(record.predicted_urgency),
        predicted_risk_level=RiskLevel(record.predicted_risk_level),
        request_summary=record.request_summary,
        generated_draft=record.generated_draft,
        sources=[DraftSource.model_validate(s) for s in (record.sources_json or [])],
        guardrail_flags=list(record.guardrail_flags or []),
        knowledge_brain_status=record.knowledge_brain_status,
        requires_human_approval=record.requires_human_approval,
        next_action_or_followup=record.next_action_or_followup,
        human_edited_reply=record.human_edited_reply,
        final_sent_reply=record.final_sent_reply,
        approval_outcome=ApprovalOutcome(record.approval_outcome),
        correction_reason=(
            CorrectionReason(record.correction_reason) if record.correction_reason else None
        ),
        correction_notes=record.correction_notes,
        reviewer_id=record.reviewer_id,
        counted_as_unedited=record.counted_as_unedited,
        escalated_to_task1_id=record.escalated_to_task1_id,
        prompt_version=record.prompt_version,
        model_used=record.model_used,
        sent_at=record.sent_at,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def to_outbound_response(record: OutboundSendLogRecord) -> OutboundSendResponse:
    return OutboundSendResponse(
        send_id=record.send_id,
        review_id=record.review_id,
        email_id=record.email_id,
        idempotency_key=record.idempotency_key,
        recipient_redacted=record.recipient_redacted,
        subject=record.subject,
        body_sha256=record.body_sha256,
        body_preview_redacted=record.body_preview_redacted,
        transport_mode=record.transport_mode,
        send_mode=record.send_mode,
        validation_passed=record.validation_passed,
        sent_at=record.sent_at,
    )


class InboxReviewService:
    """Coordinates intake, persistence, human review actions, simulated send, and streaks."""

    def __init__(
        self,
        *,
        db: Session,
        pipeline: InboxAgentPipeline,
        settings: InboxAgentSettings | None = None,
    ) -> None:
        self.db = db
        self.pipeline = pipeline
        self.settings = settings or get_settings()
        self.autonomy = AutonomyPolicyEngine(db, settings=self.settings)
        self.feedback = PromptFeedbackManager(db)
        self.sender = SimulatedEmailTransport(db)

    async def ingest_email(
        self,
        email: IncomingEmail,
        *,
        idempotency_key: str | None = None,
    ) -> IngestEmailResponse:
        """Process an incoming email idempotently, queuing for review or auto-sending if eligible."""
        resolved_key = (idempotency_key or f"email:{email.id}").strip()
        existing = self.db.scalar(
            select(ReviewItemRecord).where(ReviewItemRecord.idempotency_key == resolved_key)
        )
        if existing is not None:
            existing_send = self.db.scalar(
                select(OutboundSendLogRecord).where(
                    OutboundSendLogRecord.review_id == existing.review_id
                )
            )
            return IngestEmailResponse(
                duplicate_suppressed=True,
                review=to_review_response(existing),
                outbound_send=to_outbound_response(existing_send) if existing_send else None,
            )

        active_prompt = self.feedback.get_active_version()
        draft = await self.pipeline.process_email(
            email,
            system_prompt_override=active_prompt.system_instructions,
        )

        sender_redacted = redact_email_address(email.sender_email)
        review_record = ReviewItemRecord(
            email_id=email.id,
            idempotency_key=resolved_key,
            sender_email=email.sender_email,
            sender_email_redacted=sender_redacted,
            sender_name=email.sender_name,
            account_id=email.account_id,
            thread_id=email.thread_id,
            subject=email.subject,
            body=email.body,
            predicted_category=draft.email_category.value,
            predicted_urgency=draft.urgency.value,
            predicted_risk_level=draft.risk_level.value,
            request_summary=draft.request_summary,
            generated_draft=draft.suggested_reply,
            sources_json=[s.model_dump(mode="json") for s in draft.sources],
            guardrail_flags=list(draft.guardrail_flags),
            knowledge_brain_status=draft.knowledge_brain_status,
            requires_human_approval=draft.requires_human_approval,
            next_action_or_followup=draft.next_action_or_followup,
            approval_outcome=ApprovalOutcome.PENDING.value,
            prompt_version=active_prompt.version_id,
            model_used=draft.model_used,
        )
        self.db.add(review_record)
        self.db.commit()
        self.db.refresh(review_record)

        record_audit_event(
            self.db,
            event_type="email_ingested",
            actor="inbox_pipeline",
            review_id=review_record.review_id,
            category=draft.email_category.value,
            details={
                "email_id": email.id,
                "sender": sender_redacted,
                "risk_level": draft.risk_level.value,
                "kb_status": draft.knowledge_brain_status,
                "requires_human_approval": draft.requires_human_approval,
                "prompt_version": active_prompt.version_id,
            },
        )

        # Check 20-consecutive-unedited-draft autonomy eligibility + safety locks
        outbound_send: OutboundSendResponse | None = None
        if self.autonomy.can_auto_send(
            category=draft.email_category,
            risk_level=draft.risk_level,
            guardrail_flags=draft.guardrail_flags,
            knowledge_brain_status=draft.knowledge_brain_status,
            requires_human_approval=draft.requires_human_approval,
        ):
            try:
                outbound_send = await self.sender.send(
                    review_id=review_record.review_id,
                    email_id=review_record.email_id,
                    idempotency_key=f"send:{review_record.idempotency_key}",
                    recipient_email=review_record.sender_email,
                    subject=f"Re: {review_record.subject}",
                    reply_body=review_record.generated_draft,
                    send_mode="autonomous",
                    actor="autonomy_engine",
                )
                review_record.approval_outcome = ApprovalOutcome.AUTO_SENT.value
                review_record.final_sent_reply = review_record.generated_draft
                review_record.reviewer_id = "autonomy_engine"
                review_record.counted_as_unedited = True
                review_record.sent_at = outbound_send.sent_at
                self.db.commit()
                self.db.refresh(review_record)
            except (OutboundValidationError, DuplicateSendError) as exc:
                # Quality/validation failure resets streak and falls back to human review
                self.autonomy.record_outcome(
                    category=draft.email_category,
                    counted_as_unedited=False,
                    actor="autonomy_engine",
                    review_id=review_record.review_id,
                    reset_reason=f"Auto-send validation failure: {exc}",
                )

        return IngestEmailResponse(
            duplicate_suppressed=False,
            review=to_review_response(review_record),
            outbound_send=outbound_send,
        )

    def list_reviews(
        self,
        *,
        outcome: ApprovalOutcome | None = None,
        category: EmailCategory | None = None,
        limit: int = 50,
    ) -> tuple[int, list[ReviewItemRecord]]:
        count_stmt = select(func.count()).select_from(ReviewItemRecord)
        stmt = select(ReviewItemRecord).order_by(desc(ReviewItemRecord.created_at)).limit(limit)
        if outcome is not None:
            count_stmt = count_stmt.where(ReviewItemRecord.approval_outcome == outcome.value)
            stmt = stmt.where(ReviewItemRecord.approval_outcome == outcome.value)
        if category is not None:
            count_stmt = count_stmt.where(ReviewItemRecord.predicted_category == category.value)
            stmt = stmt.where(ReviewItemRecord.predicted_category == category.value)
        total = int(self.db.scalar(count_stmt) or 0)
        return total, list(self.db.scalars(stmt))

    def get_review(self, review_id: str) -> ReviewItemRecord:
        record = self.db.get(ReviewItemRecord, review_id)
        if record is None:
            raise ReviewNotFoundError(f"Review item '{review_id}' not found.")
        return record

    async def apply_review_action(
        self,
        review_id: str,
        payload: ReviewActionRequest,
    ) -> tuple[ReviewItemRecord, OutboundSendResponse | None]:
        """Apply human review decision, enforce comparison/send rules, and update streak."""
        record = self.get_review(review_id)
        if record.approval_outcome != ApprovalOutcome.PENDING.value:
            raise ReviewAlreadyFinalizedError(
                f"Review '{review_id}' is already finalized ({record.approval_outcome})."
            )

        category = EmailCategory(record.predicted_category)

        if payload.action == ReviewActionType.ESCALATE_TO_EXPERT:
            if payload.correction_reason is None:
                raise ReviewValidationError(
                    "correction_reason is required when escalating a draft to an expert."
                )
            task1_esc_id: str | None = None
            if payload.forward_to_task1:
                task1_esc_id = await self.pipeline.knowledge_client.create_escalation(
                    query=f"{record.subject}: {record.body[:500]}",
                    reason=payload.correction_reason.value,
                    priority=record.predicted_risk_level,
                    conversation_id=record.thread_id or record.email_id,
                    requester_email=record.sender_email_redacted,
                    context_summary=payload.correction_notes or record.request_summary,
                )

            record.approval_outcome = ApprovalOutcome.ESCALATED_TO_EXPERT.value
            record.correction_reason = payload.correction_reason.value
            record.correction_notes = payload.correction_notes
            record.reviewer_id = payload.reviewer_id
            record.counted_as_unedited = False
            record.escalated_to_task1_id = task1_esc_id
            self.db.commit()
            self.db.refresh(record)

            self.autonomy.record_outcome(
                category=category,
                counted_as_unedited=False,
                actor=payload.reviewer_id,
                review_id=record.review_id,
                reset_reason=f"Escalated ({payload.correction_reason.value})",
            )
            record_audit_event(
                self.db,
                event_type="review_escalated",
                actor=payload.reviewer_id,
                review_id=record.review_id,
                category=category.value,
                details={
                    "correction_reason": payload.correction_reason.value,
                    "task1_escalation_id": task1_esc_id,
                },
            )
            return record, None

        # Sending actions: approve_as_is, edit_and_send, reject_and_replace
        if payload.action == ReviewActionType.APPROVE_AS_IS:
            if (
                record.knowledge_brain_status == "unavailable"
                and (
                    payload.edited_reply is None
                    or is_draft_unedited(record.generated_draft, payload.edited_reply)
                )
            ):
                raise Task1UnavailableApprovalError(
                    "Cannot approve draft as-is when Task 1 Knowledge Brain was unavailable; "
                    "edit/replace the reply or escalate to an expert."
                )
            candidate_reply = (
                payload.edited_reply
                if payload.edited_reply is not None
                else record.generated_draft
            )
            unedited = is_draft_unedited(record.generated_draft, candidate_reply)
            if unedited:
                effective_outcome = ApprovalOutcome.APPROVED_AS_IS
                edited_reply_to_store = None
                correction_reason = None
            else:
                # Clicking approve after modifying text MUST NOT count as unedited
                effective_outcome = ApprovalOutcome.EDITED_AND_SENT
                edited_reply_to_store = candidate_reply
                correction_reason = payload.correction_reason or CorrectionReason.OTHER
        else:
            if not payload.edited_reply or not payload.edited_reply.strip():
                raise ReviewValidationError(
                    f"edited_reply is required for action '{payload.action.value}'."
                )
            if payload.correction_reason is None:
                raise ReviewValidationError(
                    f"correction_reason is required for action '{payload.action.value}'."
                )
            candidate_reply = payload.edited_reply.strip()
            unedited = False
            effective_outcome = (
                ApprovalOutcome.EDIT_AND_SEND.value  # type: ignore[attr-defined]
                if False
                else (
                    ApprovalOutcome.EDITED_AND_SENT
                    if payload.action == ReviewActionType.EDIT_AND_SEND
                    else ApprovalOutcome.REJECTED_AND_REPLACED
                )
            )
            edited_reply_to_store = candidate_reply
            correction_reason = payload.correction_reason

        # Even human-edited replies must pass safety/outbound validation before simulated send
        unsafe_commitments = detect_unauthorized_reply_commitments(candidate_reply)
        if unsafe_commitments and payload.action == ReviewActionType.APPROVE_AS_IS and unedited:
            raise ReviewValidationError(
                f"Cannot approve unedited reply containing policy violations: {unsafe_commitments}"
            )

        send_idem_key = payload.idempotency_key or f"send:{record.idempotency_key}"
        try:
            outbound_send = await self.sender.send(
                review_id=record.review_id,
                email_id=record.email_id,
                idempotency_key=send_idem_key,
                recipient_email=record.sender_email,
                subject=f"Re: {record.subject}",
                reply_body=candidate_reply,
                send_mode="human_approved",
                actor=payload.reviewer_id,
            )
        except OutboundValidationError as exc:
            self.autonomy.record_outcome(
                category=category,
                counted_as_unedited=False,
                actor=payload.reviewer_id,
                review_id=record.review_id,
                reset_reason=f"Outbound validation failed: {exc}",
            )
            raise ReviewValidationError(str(exc)) from exc

        record.human_edited_reply = edited_reply_to_store
        record.final_sent_reply = candidate_reply
        record.approval_outcome = effective_outcome.value
        record.correction_reason = correction_reason.value if correction_reason else None
        record.correction_notes = payload.correction_notes
        record.reviewer_id = payload.reviewer_id
        record.counted_as_unedited = unedited
        record.sent_at = outbound_send.sent_at
        self.db.commit()
        self.db.refresh(record)

        self.autonomy.record_outcome(
            category=category,
            counted_as_unedited=unedited,
            actor=payload.reviewer_id,
            review_id=record.review_id,
            reset_reason=(
                None
                if unedited
                else f"{effective_outcome.value} ({record.correction_reason or 'modified'})"
            ),
        )
        record_audit_event(
            self.db,
            event_type=f"review_{effective_outcome.value}",
            actor=payload.reviewer_id,
            review_id=record.review_id,
            category=category.value,
            details={
                "counted_as_unedited": unedited,
                "correction_reason": record.correction_reason,
                "send_id": outbound_send.send_id,
                "prompt_version": record.prompt_version,
            },
        )
        return record, outbound_send
