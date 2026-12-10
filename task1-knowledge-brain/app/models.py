"""SQLAlchemy ORM models backing Task 1 ingestion status, manifest, chunks, vectors, and escalations."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class IngestionRunRecord(Base):
    """Persisted record of an ingestion run request and its execution counters."""

    __tablename__ = "ingestion_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    source_label: Mapped[str] = mapped_column(String(100), nullable=False, default="default")
    seed_urls: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    full_refresh: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    max_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    dry_run: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    pages_discovered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pages_indexed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    images_extracted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EscalationRecord(Base):
    """Persisted human-in-the-loop escalation ticket."""

    __tablename__ = "escalations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open")
    query: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    conversation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    requester_email: Mapped[str | None] = mapped_column(String(254), nullable=True)
    context_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_context: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default=list)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(192), nullable=True, unique=True, index=True
    )
    resolve_idempotency_key: Mapped[str | None] = mapped_column(String(192), nullable=True)
    resolved_by: Mapped[str | None] = mapped_column(String(150), nullable=True)
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_sources: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    knowledge_record_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    eval_case_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ManifestEntryRecord(Base):
    """Persistent URL manifest tracking sitemap state across ingestion runs."""

    __tablename__ = "ingestion_manifest"

    url: Mapped[str] = mapped_column(String(2048), primary_key=True)
    source_label: Mapped[str] = mapped_column(String(100), nullable=False, default="default", index=True)
    state: Mapped[str] = mapped_column(String(32), nullable=False, default="new", index=True)
    lastmod: Mapped[str | None] = mapped_column(String(64), nullable=True)
    changefreq: Mapped[str | None] = mapped_column(String(32), nullable=True)
    priority: Mapped[str | None] = mapped_column(String(16), nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    last_ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    crawl_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    etag: Mapped[str | None] = mapped_column(String(256), nullable=True)
    last_modified_header: Mapped[str | None] = mapped_column(String(128), nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    raw_payload: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class CrawlCheckpointRecord(Base):
    """Per-run checkpoint tracking individual URL fetch attempts and outcomes."""

    __tablename__ = "crawl_checkpoints"
    __table_args__ = (UniqueConstraint("run_id", "url", name="uq_crawl_checkpoint_run_url"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class NormalizedArticleRecord(Base):
    """Persisted normalized article representation independent of raw HTML."""

    __tablename__ = "normalized_articles"

    article_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_url: Mapped[str] = mapped_column(String(2048), nullable=False, unique=True, index=True)
    article_title: Mapped[str] = mapped_column(String(512), nullable=False)
    lastmod: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    normalized_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class ArticleChunkRecord(Base):
    """Persisted context-preserving chunk linked to its source article and images."""

    __tablename__ = "article_chunks"
    __table_args__ = (UniqueConstraint("article_id", "chunk_index", name="uq_article_chunk_index"),)

    chunk_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    article_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    article_title: Mapped[str] = mapped_column(String(512), nullable=False)
    section_heading: Mapped[str] = mapped_column(String(512), nullable=False)
    heading_hierarchy: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    image_refs: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default=list)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class ChunkVectorRecord(Base):
    """Persisted dense vector, indexed text, and metadata for SQLite retrieval."""

    __tablename__ = "chunk_vectors"

    chunk_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    article_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    embedding_model: Mapped[str] = mapped_column(String(150), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_json: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    indexed_text: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class ImageAssetRecord(Base):
    """Persisted screenshot/image fetch state and Claude vision description."""

    __tablename__ = "image_assets"

    image_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    article_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    image_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    local_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    image_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    ui_labels: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    steps_or_controls: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    uncertain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    uncertainty_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    surrounding_context: Mapped[str] = mapped_column(Text, nullable=False, default="")
    model_used: Mapped[str | None] = mapped_column(String(150), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )


class IngestionVersionSnapshotRecord(Base):
    """Pre-mutation article/manifest snapshot enabling deterministic run rollback."""

    __tablename__ = "ingestion_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    article_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_manifest_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    previous_article_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    previous_chunks_json: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class VersionedKnowledgeRecord(Base):
    """Separate versioned human-approved knowledge entry with scope and expiration."""

    __tablename__ = "versioned_knowledge"

    knowledge_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    escalation_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    approved_answer: Mapped[str] = mapped_column(Text, nullable=False)
    verified_sources: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    scope: Mapped[str] = mapped_column(String(32), nullable=False, default="global", index=True)
    applicable_account_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_by: Mapped[str] = mapped_column(String(150), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class EvaluationCaseRecord(Base):
    """Evaluation case persisted from resolved escalations for regression testing."""

    __tablename__ = "evaluation_cases"

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    escalation_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str] = mapped_column(Text, nullable=False)
    verified_sources: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    scope: Mapped[str] = mapped_column(String(32), nullable=False, default="global")
    applicable_account_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class Task1AuditLogRecord(Base):
    """Structured audit log entry capturing Task 1 queries, escalations, and ingestion actions."""

    __tablename__ = "task1_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(150), nullable=False, default="system")
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
