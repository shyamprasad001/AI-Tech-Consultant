"""SQLAlchemy ORM models for human reviews, simulated sends, streaks, prompt versions, and audits."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from inbox_agent.database import Task2Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class ReviewItemRecord(Task2Base):
    """Persisted inbox triage, draft, human review action, and final reply."""

    __tablename__ = "inbox_reviews"

    review_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    email_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    idempotency_key: Mapped[str] = mapped_column(String(192), nullable=False, unique=True)
    sender_email: Mapped[str] = mapped_column(String(254), nullable=False)
    sender_email_redacted: Mapped[str] = mapped_column(String(254), nullable=False)
    sender_name: Mapped[str | None] = mapped_column(String(150), nullable=True)
    account_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    subject: Mapped[str] = mapped_column(String(500), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)

    predicted_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    predicted_urgency: Mapped[str] = mapped_column(String(32), nullable=False)
    predicted_risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    request_summary: Mapped[str] = mapped_column(Text, nullable=False)
    generated_draft: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default=list)
    guardrail_flags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    knowledge_brain_status: Mapped[str] = mapped_column(String(64), nullable=False)
    requires_human_approval: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    next_action_or_followup: Mapped[str] = mapped_column(Text, nullable=False)

    human_edited_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_sent_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_outcome: Mapped[str] = mapped_column(
        String(64), nullable=False, default="pending", index=True
    )
    correction_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    correction_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_id: Mapped[str | None] = mapped_column(String(150), nullable=True)
    counted_as_unedited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    escalated_to_task1_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    model_used: Mapped[str | None] = mapped_column(String(150), nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class OutboundSendLogRecord(Task2Base):
    """Controlled simulated outbound send ledger enforcing duplicate-send prevention."""

    __tablename__ = "outbound_send_logs"

    send_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    review_id: Mapped[str] = mapped_column(String(36), nullable=False, unique=True, index=True)
    email_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    idempotency_key: Mapped[str] = mapped_column(String(192), nullable=False, unique=True)
    recipient_redacted: Mapped[str] = mapped_column(String(254), nullable=False)
    subject: Mapped[str] = mapped_column(String(500), nullable=False)
    body_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    body_preview_redacted: Mapped[str] = mapped_column(Text, nullable=False)
    transport_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="simulated")
    send_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="human_approved")
    validation_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class AutonomyStreakRecord(Task2Base):
    """Tracks the 20-consecutive-unedited-draft rule and high-risk locks per category."""

    __tablename__ = "autonomy_streaks"

    category: Mapped[str] = mapped_column(String(64), primary_key=True)
    consecutive_unedited_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_approved_as_is: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_edited_or_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    eligible_for_autonomy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    autonomy_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    high_risk_locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_reset_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class PromptVersionRecord(Task2Base):
    """Versioned drafting instructions and learned patterns with regression eval scores."""

    __tablename__ = "prompt_versions"

    version_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="candidate", index=True)
    system_instructions: Mapped[str] = mapped_column(Text, nullable=False)
    learned_patterns: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    source_correction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    eval_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    eval_details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_by: Mapped[str] = mapped_column(String(150), nullable=False, default="system")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLogRecord(Task2Base):
    """PII-redacted audit trail for review decisions, sends, streaks, and prompt versions."""

    __tablename__ = "inbox_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    review_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    actor: Mapped[str] = mapped_column(String(150), nullable=False, default="system")
    details_redacted: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
