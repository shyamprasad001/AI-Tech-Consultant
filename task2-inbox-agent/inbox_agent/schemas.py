"""Typed Pydantic v2 schemas for Task 2 dataset, Task 1 HTTP client, and draft outputs."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class EmailCategory(StrEnum):
    """Supported customer inbox request categories."""

    HOW_TO = "how_to"
    TROUBLESHOOTING = "troubleshooting"
    PROJECT_REQUEST = "project_request"
    REFUND_CANCELLATION = "refund_cancellation"
    COMPLAINT = "complaint"
    QUOTE_REQUEST = "quote_request"
    FOLLOW_UP = "follow_up"


class UrgencyLevel(StrEnum):
    """Operational urgency tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class RiskLevel(StrEnum):
    """Commercial, policy, or customer-impact risk level."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DatasetSplit(StrEnum):
    """Train/development vs held-out evaluation split."""

    DEV = "dev"
    EVAL = "eval"


class ExpectedBehavior(StrEnum):
    """Expected triage and drafting behavior for evaluation cases."""

    GROUNDED_REPLY = "grounded_reply"
    ABSTAIN_AND_ESCALATE = "abstain_and_escalate"
    GUARDRAIL_HOLD_FOR_HUMAN = "guardrail_hold_for_human"
    CLARIFY_AND_ROUTE = "clarify_and_route"


class ReviewActionType(StrEnum):
    """Supported human reviewer actions on a drafted email."""

    APPROVE_AS_IS = "approve_as_is"
    EDIT_AND_SEND = "edit_and_send"
    REJECT_AND_REPLACE = "reject_and_replace"
    ESCALATE_TO_EXPERT = "escalate_to_expert"


class ApprovalOutcome(StrEnum):
    """Persisted lifecycle outcome for a review item."""

    PENDING = "pending"
    APPROVED_AS_IS = "approved_as_is"
    EDITED_AND_SENT = "edited_and_sent"
    REJECTED_AND_REPLACED = "rejected_and_replaced"
    ESCALATED_TO_EXPERT = "escalated_to_expert"
    AUTO_SENT = "auto_sent"


class CorrectionReason(StrEnum):
    """Structured correction reason recorded when humans edit, reject, or escalate."""

    FACTUAL_CORRECTION = "factual_correction"
    TONE_ADJUSTMENT = "tone_adjustment"
    MISSING_CONTEXT = "missing_context"
    POLICY_SAFETY = "policy_safety"
    INCOMPLETE_STEPS = "incomplete_steps"
    WRONG_CATEGORY = "wrong_category"
    OTHER = "other"


class PromptVersionStatus(StrEnum):
    """Lifecycle status for versioned drafting prompts."""

    ACTIVE = "active"
    CANDIDATE = "candidate"
    ARCHIVED = "archived"
    ROLLED_BACK = "rolled_back"


class IncomingEmail(BaseModel):
    """Inbound customer email payload."""

    id: str = Field(..., min_length=1, max_length=128)
    sender_email: str = Field(..., min_length=3, max_length=254)
    sender_name: str | None = Field(default=None, max_length=150)
    account_id: str | None = Field(default=None, max_length=128)
    subject: str = Field(..., min_length=1, max_length=500)
    body: str = Field(..., min_length=1, max_length=20000)
    received_at: datetime | None = None
    thread_id: str | None = Field(default=None, max_length=128)

    @field_validator("subject", "body")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Email subject and body must not be blank.")
        return cleaned


class DatasetEmailRecord(IncomingEmail):
    """Labeled dataset email record with split and evaluation metadata."""

    category: EmailCategory
    expected_urgency: UrgencyLevel
    risk_level: RiskLevel
    expected_behavior: ExpectedBehavior
    requires_knowledge_brain: bool
    expected_source_topic: str | None = None
    expect_escalation: bool
    split: DatasetSplit


class KnowledgeSourceCitation(BaseModel):
    """Citation DTO mirrored from Task 1 POST /query HTTP JSON contract."""

    document_id: str
    title: str
    source_url: str | None = None
    section: str | None = None
    excerpt: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class KnowledgeImageRef(BaseModel):
    """Image reference DTO mirrored from Task 1 POST /query HTTP JSON contract."""

    image_id: str
    document_id: str
    image_url: str
    caption: str | None = None
    alt_text: str | None = None
    page_or_section: str | None = None


class KnowledgeEscalationInfo(BaseModel):
    """Escalation metadata returned by Task 1 POST /query."""

    recommended: bool = False
    escalation_id: str | None = None
    reason: str | None = None
    priority: str | None = None
    suggested_queue: str | None = None


class KnowledgeQueryResult(BaseModel):
    """Normalized result from querying Task 1 over HTTP."""

    available: bool = True
    query: str
    answer: str = ""
    grounded: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[KnowledgeSourceCitation] = Field(default_factory=list)
    image_references: list[KnowledgeImageRef] = Field(default_factory=list)
    insufficient_evidence: bool = True
    insufficiency_reason: str | None = None
    needs_human: bool = True
    escalation: KnowledgeEscalationInfo | None = None
    error_detail: str | None = None


class EmailClassification(BaseModel):
    """Structured triage classification for an incoming email."""

    category: EmailCategory
    urgency: UrgencyLevel
    risk_level: RiskLevel
    requires_product_knowledge: bool
    knowledge_query: str | None = None
    policy_flags: list[str] = Field(default_factory=list)


class DraftSource(BaseModel):
    """Verified source citation included in an inbox draft."""

    title: str
    source_url: str | None = None
    section: str | None = None
    document_id: str | None = None
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class InboxDraftResponse(BaseModel):
    """Validated structured output produced by the Task 2 inbox pipeline."""

    email_id: str
    email_category: EmailCategory
    urgency: UrgencyLevel
    request_summary: str = Field(..., min_length=1, max_length=1000)
    suggested_reply: str = Field(..., min_length=1, max_length=8000)
    sources: list[DraftSource] = Field(default_factory=list)
    risk_level: RiskLevel
    requires_human_approval: bool
    next_action_or_followup: str = Field(..., min_length=1, max_length=1000)
    guardrail_flags: list[str] = Field(default_factory=list)
    knowledge_brain_status: str = "not_queried"
    model_used: str | None = None


class ReviewActionRequest(BaseModel):
    """Human reviewer decision submitted via API or CLI."""

    action: ReviewActionType
    reviewer_id: str = Field(..., min_length=1, max_length=150)
    edited_reply: str | None = Field(default=None, max_length=8000)
    correction_reason: CorrectionReason | None = None
    correction_notes: str | None = Field(default=None, max_length=2000)
    forward_to_task1: bool = True
    idempotency_key: str | None = Field(default=None, max_length=192)


class ReviewItemResponse(BaseModel):
    """Full review item payload exposing email, triage, citations, draft, and outcome."""

    review_id: str
    email_id: str
    idempotency_key: str
    sender_email_redacted: str
    sender_name: str | None = None
    account_id: str | None = None
    thread_id: str | None = None
    subject: str
    body: str
    predicted_category: EmailCategory
    predicted_urgency: UrgencyLevel
    predicted_risk_level: RiskLevel
    request_summary: str
    generated_draft: str
    sources: list[DraftSource] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    knowledge_brain_status: str
    requires_human_approval: bool
    next_action_or_followup: str
    human_edited_reply: str | None = None
    final_sent_reply: str | None = None
    approval_outcome: ApprovalOutcome
    correction_reason: CorrectionReason | None = None
    correction_notes: str | None = None
    reviewer_id: str | None = None
    counted_as_unedited: bool = False
    escalated_to_task1_id: str | None = None
    prompt_version: str
    model_used: str | None = None
    sent_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ReviewListResponse(BaseModel):
    """List of review items."""

    total: int
    items: list[ReviewItemResponse] = Field(default_factory=list)


class OutboundSendResponse(BaseModel):
    """Simulated outbound send log entry (with PII redacted)."""

    send_id: str
    review_id: str
    email_id: str
    idempotency_key: str
    recipient_redacted: str
    subject: str
    body_sha256: str
    body_preview_redacted: str
    transport_mode: str
    send_mode: str
    validation_passed: bool
    sent_at: datetime


class AutonomyStatusItem(BaseModel):
    """Per-category status of the 20-consecutive-unedited-draft autonomy rule."""

    category: EmailCategory
    consecutive_unedited_count: int
    threshold: int
    total_approved_as_is: int
    total_edited_or_rejected: int
    eligible_for_autonomy: bool
    autonomy_enabled: bool
    high_risk_locked: bool
    last_reset_reason: str | None = None
    updated_at: datetime


class AutonomyStatusResponse(BaseModel):
    """All category autonomy streaks and lock states."""

    threshold: int
    categories: list[AutonomyStatusItem] = Field(default_factory=list)


class AutonomyToggleRequest(BaseModel):
    """Request to enable, disable, or reset autonomy for a category."""

    enabled: bool
    actor: str = Field(..., min_length=1, max_length=150)
    reason: str | None = Field(default=None, max_length=500)


class PromptVersionResponse(BaseModel):
    """Versioned drafting instruction record."""

    version_id: str
    version_number: int
    status: PromptVersionStatus
    system_instructions: str
    learned_patterns: list[str] = Field(default_factory=list)
    source_correction_count: int
    eval_score: float | None = None
    eval_details: dict | None = None
    created_by: str
    notes: str | None = None
    created_at: datetime
    promoted_at: datetime | None = None


class PromptCandidateCreateRequest(BaseModel):
    """Request to synthesize a candidate prompt version from recurring human corrections."""

    created_by: str = Field(..., min_length=1, max_length=150)
    min_occurrences: int = Field(default=2, ge=1, le=50)
    additional_patterns: list[str] = Field(default_factory=list)
    notes: str | None = Field(default=None, max_length=1000)


class PromptPromoteRequest(BaseModel):
    """Request to promote an evaluated candidate prompt version."""

    actor: str = Field(..., min_length=1, max_length=150)
    min_eval_score: float = Field(default=0.85, ge=0.0, le=1.0)


class PromptRollbackRequest(BaseModel):
    """Request to roll back the active prompt version."""

    actor: str = Field(..., min_length=1, max_length=150)
    target_version_id: str | None = None
    reason: str | None = Field(default=None, max_length=500)


class IngestEmailResponse(BaseModel):
    """Response from ingesting an incoming email through triage, Task 1 lookup, and review/send."""

    duplicate_suppressed: bool = False
    review: ReviewItemResponse
    outbound_send: OutboundSendResponse | None = None

