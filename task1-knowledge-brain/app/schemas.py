"""Typed Pydantic v2 request and response schemas for the Task 1 API contract."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator


class HealthStatus(StrEnum):
    """Operational status values returned by health checks."""

    OK = "ok"
    DEGRADED = "degraded"


class IngestionJobStatus(StrEnum):
    """Lifecycle states for an ingestion run."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ROLLED_BACK = "rolled_back"


class KnowledgeScope(StrEnum):
    """Applicability scope for human-verified escalation knowledge records."""

    GLOBAL = "global"
    ACCOUNT_SPECIFIC = "account_specific"
    TEMPORARY = "temporary"


class EscalationStatus(StrEnum):
    """Lifecycle states for human escalation tickets."""

    OPEN = "open"
    RESOLVED = "resolved"


class EscalationPriority(StrEnum):
    """Priority tiers for human escalation tickets."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class DatabaseHealth(BaseModel):
    """Database connectivity status detail."""

    status: HealthStatus
    dialect: str
    detail: str | None = None


class HealthResponse(BaseModel):
    """Health check payload for liveness and database readiness."""

    status: HealthStatus
    service: str
    version: str
    environment: str
    database: DatabaseHealth
    timestamp: datetime


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    """Input payload for grounded product knowledge queries."""

    query: str = Field(..., min_length=1, max_length=4000, description="User question to answer.")
    conversation_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation identifier for multi-turn tracking.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum evidence chunks to retrieve.")
    include_images: bool = Field(
        default=True,
        description="Whether multimodal image references should be included in the response.",
    )
    metadata_filters: dict[str, str] = Field(
        default_factory=dict,
        description="Optional key-value filters for scoped retrieval.",
    )

    @field_validator("query")
    @classmethod
    def _reject_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only.")
        return cleaned


class SourceCitation(BaseModel):
    """Structured citation pointing to indexed source evidence."""

    document_id: str
    title: str
    source_url: str | None = None
    section: str | None = None
    excerpt: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class ImageReference(BaseModel):
    """Reference to an indexed product diagram, screenshot, or UI image."""

    image_id: str
    document_id: str
    image_url: str
    caption: str | None = None
    alt_text: str | None = None
    page_or_section: str | None = None


class EscalationFlag(BaseModel):
    """Flag indicating whether human review or escalation is recommended."""

    recommended: bool = False
    escalation_id: str | None = None
    reason: str | None = None
    priority: EscalationPriority | None = None
    suggested_queue: str | None = None


class QueryResponse(BaseModel):
    """Grounded answer payload with citations, images, and insufficient-evidence signals."""

    query: str
    answer: str
    grounded: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    citations: list[SourceCitation] = Field(default_factory=list)
    image_references: list[ImageReference] = Field(default_factory=list)
    insufficient_evidence: bool
    insufficiency_reason: str | None = None
    needs_human: bool = False
    escalation: EscalationFlag
    model_used: str | None = None
    generated_at: datetime


# ---------------------------------------------------------------------------
# POST /ingestion/run & GET /ingestion/status
# ---------------------------------------------------------------------------


class IngestionSummaryReport(BaseModel):
    """Run summary counters for incremental ingestion, deletions, and vision processing."""

    version_number: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    deactivated: int = 0
    failed: int = 0
    images_described: int = 0
    images_uncertain: int = 0


class IngestionRunRequest(BaseModel):
    """Request payload to queue or execute an ingestion run."""

    seed_urls: list[AnyHttpUrl] = Field(
        default_factory=list,
        description="Seed URLs targeted for ingestion.",
    )
    source_label: str = Field(
        default="brilliant-directories",
        min_length=1,
        max_length=100,
        description="Logical label identifying the source corpus.",
    )
    full_refresh: bool = Field(
        default=False,
        description="If true, re-crawl and re-index previously seen documents.",
    )
    max_pages: int = Field(default=50, ge=1, le=5000)
    dry_run: bool = Field(
        default=True,
        description="When true, records run parameters without executing crawling.",
    )
    execute_sync: bool = Field(
        default=False,
        description="When true and dry_run is false, executes incremental ingestion before returning.",
    )
    enable_vision: bool = Field(
        default=False,
        description="When true, inspect and describe article screenshots via Claude vision.",
    )


class IngestionRunResponse(BaseModel):
    """Response returned when an ingestion run is queued or executed."""

    run_id: str
    status: IngestionJobStatus
    source_label: str
    seed_urls: list[str]
    full_refresh: bool
    max_pages: int
    dry_run: bool
    version_number: int = 0
    summary: IngestionSummaryReport | None = None
    message: str
    created_at: datetime


class IngestionRunSummary(BaseModel):
    """Persisted ingestion run status summary."""

    model_config = ConfigDict(from_attributes=True)

    run_id: str
    status: IngestionJobStatus
    source_label: str
    seed_urls: list[str]
    pages_discovered: int
    pages_indexed: int
    images_extracted: int
    version_number: int = 0
    summary: IngestionSummaryReport | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class IngestionRollbackResponse(BaseModel):
    """Response returned when an ingestion run is rolled back to its prior snapshot."""

    run_id: str
    version_number: int
    status: IngestionJobStatus
    restored_articles: int
    removed_added_articles: int
    message: str
    rolled_back_at: datetime


class IngestionStatusResponse(BaseModel):
    """Response listing recent ingestion runs and the latest run."""

    total_runs: int
    latest_run: IngestionRunSummary | None = None
    runs: list[IngestionRunSummary] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# POST /escalations & POST /escalations/{id}/resolve
# ---------------------------------------------------------------------------


class EscalationCreateRequest(BaseModel):
    """Request payload to create a human escalation ticket."""

    query: str = Field(..., min_length=1, max_length=4000)
    reason: str = Field(..., min_length=1, max_length=1000)
    priority: EscalationPriority = EscalationPriority.MEDIUM
    conversation_id: str | None = Field(default=None, max_length=128)
    requester_email: str | None = Field(default=None, max_length=254)
    context_summary: str | None = Field(default=None, max_length=4000)


class EscalationResolveRequest(BaseModel):
    """Request payload to resolve an open escalation ticket and publish versioned knowledge."""

    resolved_by: str = Field(..., min_length=1, max_length=150)
    resolution_notes: str = Field(..., min_length=1, max_length=4000)
    verified_sources: list[str] = Field(default_factory=list)
    approved_answer: str | None = Field(default=None, max_length=4000)
    knowledge_scope: KnowledgeScope = KnowledgeScope.GLOBAL
    applicable_account_id: str | None = Field(default=None, max_length=128)
    expires_at: datetime | None = None
    review_after_days: int | None = Field(default=90, ge=1, le=3650)
    publish_to_knowledge_base: bool = True


class EscalationResponse(BaseModel):
    """Persisted escalation ticket representation."""

    model_config = ConfigDict(from_attributes=True)

    escalation_id: str
    status: EscalationStatus
    query: str
    reason: str
    priority: EscalationPriority
    conversation_id: str | None = None
    requester_email: str | None = None
    context_summary: str | None = None
    retrieved_context: list[dict] = Field(default_factory=list)
    resolved_by: str | None = None
    resolution_notes: str | None = None
    approved_answer: str | None = None
    verified_sources: list[str] = Field(default_factory=list)
    knowledge_record_id: str | None = None
    eval_case_id: str | None = None
    created_at: datetime
    updated_at: datetime
    resolved_at: datetime | None = None


class EscalationListResponse(BaseModel):
    """Paginated/filtered list of escalation tickets."""

    total: int
    items: list[EscalationResponse] = Field(default_factory=list)
