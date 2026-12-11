"""SQLAlchemy ORM models for append-only scope versions and approval audit logs."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Task3Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class ScopeVersionRecord(Task3Base):
    """Immutable-snapshot versioned scope, estimate, proposal, and approval record."""

    __tablename__ = "scope_versions"
    __table_args__ = (UniqueConstraint("project_id", "version_number", name="uq_proj_version"),)

    version_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="draft", index=True)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(192), nullable=True, unique=True, index=True
    )
    parent_version_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    meeting_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    package_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    change_report_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    estimate_summary_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    assumptions: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    unresolved_questions: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_by: Mapped[str] = mapped_column(String(150), nullable=False, default="system")
    reviewed_by: Mapped[str | None] = mapped_column(String(150), nullable=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    released_to_client: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ScopeAuditEventRecord(Task3Base):
    """Append-only audit trail recording every draft, diff, approval, rejection, and release block."""

    __tablename__ = "scope_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version_id: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(150), nullable=False)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
