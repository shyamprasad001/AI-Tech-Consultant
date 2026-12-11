"""Typed Pydantic v2 schemas for transcripts, chunks, extracted requirements, and project views."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RequirementStatus(StrEnum):
    """Verification status of an extracted requirement."""

    CONFIRMED = "confirmed"
    UNCLEAR = "unclear"
    DISPUTED = "disputed"
    DROPPED = "dropped"


class RequirementPriority(StrEnum):
    """Priority tier of an extracted requirement."""

    MUST_HAVE = "must_have"
    SHOULD_HAVE = "should_have"
    OPTIONAL = "optional"


class ExistingSolutionStatus(StrEnum):
    """Pre-feasibility indicator noting whether a platform setting might already exist."""

    UNKNOWN = "unknown"
    NEEDS_FEASIBILITY_CHECK = "needs_feasibility_check"
    POTENTIALLY_CONFIGURABLE = "potentially_configurable"
    CUSTOM_BUILD_LIKELY = "custom_build_likely"


class EstimateStatus(StrEnum):
    """Estimation readiness status (estimation deferred to later milestone)."""

    PENDING_ESTIMATION = "pending_estimation"
    BLOCKED_ON_CLARIFICATION = "blocked_on_clarification"


class ScopeChangeType(StrEnum):
    """Types of scope updates observed across linked follow-up meetings."""

    ADDED = "added"
    DROPPED = "dropped"
    MODIFIED_DATE = "modified_date"
    CLARIFIED = "clarified"


class TranscriptTurn(BaseModel):
    """Single timestamped speaker utterance from a meeting transcript."""

    turn_index: int = Field(..., ge=0)
    timestamp: str
    speaker: str
    role: str | None = None
    section: str | None = None
    text: str


class TranscriptDocument(BaseModel):
    """Original preserved meeting transcript with metadata and parsed turns."""

    meeting_id: str
    project_id: str
    parent_meeting_id: str | None = None
    title: str
    meeting_date: str
    participants: list[str] = Field(default_factory=list)
    raw_text: str
    raw_sha256: str
    turns: list[TranscriptTurn] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class TranscriptChunk(BaseModel):
    """Section/overlap-aware transcript chunk retaining speaker and timestamp context."""

    chunk_id: str
    meeting_id: str
    project_id: str
    meeting_date: str
    section_title: str
    chunk_index: int = Field(..., ge=0)
    turn_start: int = Field(..., ge=0)
    turn_end: int = Field(..., ge=0)
    timestamp_start: str
    timestamp_end: str
    speakers: list[str] = Field(default_factory=list)
    overlap_turn_count: int = Field(default=0, ge=0)
    formatted_text: str


class SourcePassageRef(BaseModel):
    """Exact traceability pointer back to an original transcript passage."""

    meeting_id: str
    meeting_date: str
    chunk_id: str
    speaker: str
    timestamp_start: str
    timestamp_end: str
    turn_start: int = Field(..., ge=0)
    turn_end: int = Field(..., ge=0)
    quote: str = Field(..., min_length=1)


class ExtractedRequirement(BaseModel):
    """Structured product requirement separating explicit asks from inferences."""

    requirement_id: str
    description: str = Field(..., min_length=1)
    source_ref: SourcePassageRef
    additional_source_refs: list[SourcePassageRef] = Field(default_factory=list)
    status: RequirementStatus = RequirementStatus.CONFIRMED
    priority: RequirementPriority = RequirementPriority.SHOULD_HAVE
    is_inferred: bool = False
    inference_rationale: str | None = None
    existing_solution_status: ExistingSolutionStatus = (
        ExistingSolutionStatus.NEEDS_FEASIBILITY_CHECK
    )
    acceptance_criteria: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    estimate_status: EstimateStatus = EstimateStatus.PENDING_ESTIMATION
    topic: str | None = None


class ExtractedDecision(BaseModel):
    """Decision captured from the meeting transcript."""

    decision_id: str
    summary: str
    decided_by: str | None = None
    is_inferred: bool = False
    source_ref: SourcePassageRef


class ExtractedConstraint(BaseModel):
    """Technical, timeline, budget, compliance, or dependency constraint."""

    constraint_id: str
    category: str = "technical"
    description: str
    is_inferred: bool = False
    source_ref: SourcePassageRef


class ExtractedOpenQuestion(BaseModel):
    """Ambiguity, external question, or missing detail flagged for clarification."""

    question_id: str
    question: str
    reason: str = "ambiguity"
    related_requirement_ids: list[str] = Field(default_factory=list)
    source_ref: SourcePassageRef


class ExtractedCommitment(BaseModel):
    """Action item or delivery commitment expressed during the meeting."""

    commitment_id: str
    owner: str
    description: str
    target_date: str | None = None
    is_inferred: bool = False
    source_ref: SourcePassageRef


class ContradictionFlag(BaseModel):
    """Detected contradiction or conflict across statements or meetings."""

    contradiction_id: str
    topic: str
    summary: str
    source_refs: list[SourcePassageRef] = Field(default_factory=list)
    clarifying_question: str


class ScopeChangeNotice(BaseModel):
    """Change event captured in a follow-up meeting linked to an earlier meeting."""

    change_type: ScopeChangeType
    description: str
    target_requirement_hint: str | None = None
    previous_value: str | None = None
    new_value: str | None = None
    source_ref: SourcePassageRef


class ChunkExtractionResult(BaseModel):
    """Structured extraction output produced for a single transcript chunk."""

    chunk_id: str
    requirements: list[ExtractedRequirement] = Field(default_factory=list)
    decisions: list[ExtractedDecision] = Field(default_factory=list)
    constraints: list[ExtractedConstraint] = Field(default_factory=list)
    open_questions: list[ExtractedOpenQuestion] = Field(default_factory=list)
    commitments: list[ExtractedCommitment] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    scope_changes: list[ScopeChangeNotice] = Field(default_factory=list)


class MeetingExtractionResult(BaseModel):
    """Merged extraction result for a single meeting transcript."""

    meeting_id: str
    project_id: str
    parent_meeting_id: str | None = None
    title: str
    meeting_date: str
    raw_sha256: str
    chunks: list[TranscriptChunk] = Field(default_factory=list)
    requirements: list[ExtractedRequirement] = Field(default_factory=list)
    decisions: list[ExtractedDecision] = Field(default_factory=list)
    constraints: list[ExtractedConstraint] = Field(default_factory=list)
    open_questions: list[ExtractedOpenQuestion] = Field(default_factory=list)
    commitments: list[ExtractedCommitment] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    scope_changes: list[ScopeChangeNotice] = Field(default_factory=list)
    model_used: str | None = None


class ProjectScopeView(BaseModel):
    """Unified project-level view merging one or more linked meeting transcripts."""

    project_id: str
    meeting_ids: list[str] = Field(default_factory=list)
    delivery_targets: list[str] = Field(default_factory=list)
    current_target_date: str | None = None
    requirements: list[ExtractedRequirement] = Field(default_factory=list)
    explicit_requirements_count: int = 0
    inferred_requirements_count: int = 0
    decisions: list[ExtractedDecision] = Field(default_factory=list)
    constraints: list[ExtractedConstraint] = Field(default_factory=list)
    open_questions: list[ExtractedOpenQuestion] = Field(default_factory=list)
    commitments: list[ExtractedCommitment] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    scope_changes: list[ScopeChangeNotice] = Field(default_factory=list)
    source_transcripts: list[dict[str, str]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Product Feasibility Check (via Task 1 HTTP API)
# ---------------------------------------------------------------------------


class FeasibilityCategory(StrEnum):
    """Four mutually exclusive feasibility classifications."""

    EXISTING_CONFIGURATION = "existing_configuration"
    EXISTING_FEATURE_WITH_LIMITATION = "existing_feature_with_limitation"
    POTENTIAL_CUSTOM_DEVELOPMENT = "potential_custom_development"
    NEEDS_CLARIFICATION = "needs_clarification"


class FeasibilityCitation(BaseModel):
    """Evidence citation returned by Task 1 Knowledge Brain over HTTP."""

    document_id: str
    title: str
    source_url: str | None = None
    section: str | None = None
    excerpt: str
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class FeasibilityImageRef(BaseModel):
    """Image reference returned by Task 1 Knowledge Brain over HTTP."""

    image_id: str
    document_id: str
    image_url: str
    caption: str | None = None
    alt_text: str | None = None
    page_or_section: str | None = None


class RequirementFeasibility(BaseModel):
    """Feasibility verification outcome and evidence for a single requirement."""

    requirement_id: str
    requirement_description: str
    classification: FeasibilityCategory
    rationale: str
    task1_available: bool = True
    task1_grounded: bool = False
    task1_answer: str = ""
    citations: list[FeasibilityCitation] = Field(default_factory=list)
    image_references: list[FeasibilityImageRef] = Field(default_factory=list)
    limitations_noted: list[str] = Field(default_factory=list)
    requires_expert_verification: bool = False
    verification_note: str | None = None
    error_detail: str | None = None


class FeasibilityReport(BaseModel):
    """Aggregated feasibility results across all active project requirements."""

    project_id: str
    task1_reachable: bool
    items: list[RequirementFeasibility] = Field(default_factory=list)
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    model_used: str | None = None


# ---------------------------------------------------------------------------
# Scope of Work (SOW)
# ---------------------------------------------------------------------------


class ScopeRequirementItem(BaseModel):
    """Confirmed or clarified requirement mapped into the Scope of Work."""

    requirement_id: str
    description: str
    priority: RequirementPriority
    feasibility_category: FeasibilityCategory
    requires_expert_verification: bool = False
    citations: list[FeasibilityCitation] = Field(default_factory=list)
    source_ref: SourcePassageRef


class ScopeDeliverable(BaseModel):
    """Concrete deliverable with verifiable acceptance criteria."""

    deliverable_id: str
    title: str
    description: str
    linked_requirement_ids: list[str] = Field(default_factory=list)
    feasibility_category: FeasibilityCategory
    acceptance_criteria: list[str] = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)


class ScopeOfWorkDocument(BaseModel):
    """Structured Scope of Work aligned with project requirements and feasibility."""

    project_id: str
    project_title: str
    meeting_ids: list[str] = Field(default_factory=list)
    project_objective: str = Field(..., min_length=1)
    current_problem: str = Field(..., min_length=1)
    confirmed_requirements: list[ScopeRequirementItem] = Field(default_factory=list)
    proposed_solution: str = Field(..., min_length=1)
    deliverables: list[ScopeDeliverable] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    assumptions_and_dependencies: list[str] = Field(default_factory=list)
    client_responsibilities: list[str] = Field(default_factory=list)
    open_questions_and_risks: list[str] = Field(default_factory=list)
    model_used: str | None = None


# ---------------------------------------------------------------------------
# Granular Task Hour Estimation
# ---------------------------------------------------------------------------


class TaskCategory(StrEnum):
    """Engineering disciplines for granular task breakdowns."""

    REQUIREMENTS_DESIGN = "requirements_design"
    BACKEND = "backend"
    FRONTEND = "frontend"
    INTEGRATIONS_ERROR_HANDLING = "integrations_error_handling"
    TESTING_QA = "testing_qa"
    DEPLOYMENT_DOCS = "deployment_docs"


class EstimatedTask(BaseModel):
    """Granular engineering task with three-point hour estimates and uncertainty."""

    task_id: str
    deliverable_id: str
    title: str
    category: TaskCategory
    low_hours: float = Field(..., gt=0.0)
    likely_hours: float = Field(..., gt=0.0)
    high_hours: float = Field(..., gt=0.0)
    reasoning: str
    comparable_context: str
    assumptions: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    confidence_level: Literal["high", "medium", "low"] = "medium"
    uncertainty_notes: str | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> EstimatedTask:
        if not (self.low_hours <= self.likely_hours <= self.high_hours):
            raise ValueError(
                f"Invalid hour range ({self.low_hours}, {self.likely_hours}, {self.high_hours}): "
                "must satisfy low_hours <= likely_hours <= high_hours."
            )
        return self


class EstimationBreakdown(BaseModel):
    """Complete effort estimation aligned 1:1 with Scope of Work deliverables."""

    project_id: str
    tasks: list[EstimatedTask] = Field(default_factory=list)
    total_low_hours: float = Field(default=0.0, ge=0.0)
    total_likely_hours: float = Field(default=0.0, ge=0.0)
    total_high_hours: float = Field(default=0.0, ge=0.0)
    has_unverified_assumptions: bool = False
    uncertainty_summary: str
    model_used: str | None = None


# ---------------------------------------------------------------------------
# Client Proposal
# ---------------------------------------------------------------------------


class PricingConfig(BaseModel):
    """Configurable commercial parameters for proposal pricing calculations."""

    hourly_rate: float = Field(default=150.0, gt=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=10)
    tax_rate_percent: float = Field(default=0.0, ge=0.0, le=50.0)
    pricing_assumptions: list[str] = Field(
        default_factory=lambda: [
            "Estimates are time-and-materials ranges subject to human review and final sign-off.",
            "Third-party subscription, gateway, or API fees are billed directly by respective vendors.",
        ]
    )


class ProposalDeliverableSummary(BaseModel):
    """Deliverable line item inside the client proposal synced to SOW and estimates."""

    deliverable_id: str
    title: str
    feasibility_category: FeasibilityCategory
    acceptance_criteria: list[str]
    low_hours: float
    likely_hours: float
    high_hours: float


class ProposalMilestone(BaseModel):
    """Provisional milestone window in the client proposal."""

    milestone_name: str
    target_window: str
    deliverable_ids: list[str] = Field(default_factory=list)
    is_provisional: bool = True


class ProposalPricingSummary(BaseModel):
    """Calculated low/likely/high pricing summary based on configurable rate and tax."""

    hourly_rate: float
    currency: str
    tax_rate_percent: float
    low_subtotal: float
    likely_subtotal: float
    high_subtotal: float
    low_tax: float
    likely_tax: float
    high_tax: float
    low_total: float
    likely_total: float
    high_total: float
    is_provisional_estimate: bool = True
    pricing_assumptions: list[str] = Field(default_factory=list)


class ClientProposalDocument(BaseModel):
    """Client-ready proposal aligned with SOW, feasibility, and hour estimates."""

    project_id: str
    proposal_title: str
    executive_summary: str
    problem_and_solution: str
    scope_and_deliverables: list[ProposalDeliverableSummary] = Field(default_factory=list)
    timeline_and_milestones: list[ProposalMilestone] = Field(default_factory=list)
    effort_and_pricing: ProposalPricingSummary
    client_responsibilities: list[str] = Field(default_factory=list)
    exclusions_and_dependencies: list[str] = Field(default_factory=list)
    risks_and_open_questions: list[str] = Field(default_factory=list)
    approval_and_next_steps: str
    model_used: str | None = None


class MeetingToScopePackage(BaseModel):
    """Bundled output combining merged scope, feasibility, SOW, estimates, and proposal."""

    project_view: ProjectScopeView
    feasibility_report: FeasibilityReport
    scope_of_work: ScopeOfWorkDocument
    estimates: EstimationBreakdown
    proposal: ClientProposalDocument


# ---------------------------------------------------------------------------
# Follow-Up Baseline Diffing & Human Approval Gate
# ---------------------------------------------------------------------------


class ScopeDiffCategory(StrEnum):
    """Classification of differences relative to an approved baseline."""

    ADDED = "added"
    MODIFIED = "modified"
    REMOVED = "removed"
    POTENTIALLY_OUT_OF_SCOPE = "potentially_out_of_scope"
    UNRESOLVED_CONFLICTS = "unresolved_conflicts"


class ScopeVersionStatus(StrEnum):
    """Lifecycle status of a versioned scope/proposal snapshot."""

    DRAFT = "draft"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"


class ScopeDiffItem(BaseModel):
    """Single requirement/scope/conflict difference against the approved baseline."""

    diff_id: str
    category: ScopeDiffCategory
    baseline_requirement_id: str | None = None
    followup_requirement_id: str | None = None
    title: str
    description: str
    impact_notes: str
    source_refs: list[SourcePassageRef] = Field(default_factory=list)


class EstimateDiffSummary(BaseModel):
    """Hour and pricing delta between the approved baseline and revised estimates."""

    baseline_low_hours: float
    baseline_likely_hours: float
    baseline_high_hours: float
    revised_low_hours: float
    revised_likely_hours: float
    revised_high_hours: float
    delta_low_hours: float
    delta_likely_hours: float
    delta_high_hours: float
    baseline_likely_total: float
    revised_likely_total: float
    delta_likely_total: float
    currency: str
    affected_deliverable_ids: list[str] = Field(default_factory=list)
    affected_task_ids: list[str] = Field(default_factory=list)


class ScopeChangeReport(BaseModel):
    """Structured diff comparing follow-up meetings against an approved baseline."""

    project_id: str
    baseline_version_id: str
    baseline_version_number: int
    baseline_meeting_ids: list[str] = Field(default_factory=list)
    followup_meeting_ids: list[str] = Field(default_factory=list)
    items: list[ScopeDiffItem] = Field(default_factory=list)
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    previous_target_date: str | None = None
    revised_target_date: str | None = None
    estimate_diff: EstimateDiffSummary
    summary: str
    model_used: str | None = None


class ScopeVersionResponse(BaseModel):
    """Versioned scope/proposal record returned by approval and history endpoints."""

    version_id: str
    project_id: str
    version_number: int
    status: ScopeVersionStatus
    parent_version_id: str | None = None
    meeting_ids: list[str] = Field(default_factory=list)
    package: MeetingToScopePackage
    change_report: ScopeChangeReport | None = None
    estimate_summary: dict[str, object] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    created_by: str
    reviewed_by: str | None = None
    review_notes: str | None = None
    approved_at: datetime | None = None
    released_to_client: bool = False
    released_at: datetime | None = None
    created_at: datetime


class ScopeAuditEventResponse(BaseModel):
    """Single append-only audit log entry."""

    id: int
    project_id: str
    version_id: str
    event_type: str
    actor: str
    details: dict[str, object] = Field(default_factory=dict)
    created_at: datetime


class ScopeVersionHistoryResponse(BaseModel):
    """Complete immutable version and audit history for a project."""

    project_id: str
    active_approved_version_id: str | None = None
    versions: list[ScopeVersionResponse] = Field(default_factory=list)
    audit_events: list[ScopeAuditEventResponse] = Field(default_factory=list)


class VersionReviewActionRequest(BaseModel):
    """Human reviewer approval or rejection payload."""

    reviewer_id: str = Field(..., min_length=1, max_length=150)
    review_notes: str | None = Field(default=None, max_length=4000)


class ReleaseProposalRequest(BaseModel):
    """Request to release an approved version to the client."""

    actor: str = Field(..., min_length=1, max_length=150)


class TranscriptInputRequest(BaseModel):
    """API payload supplying raw transcript text or sample transcript filenames."""

    created_by: str = Field(default="consultant@company.com", min_length=1, max_length=150)
    transcript_texts: list[str] = Field(default_factory=list)
    sample_filenames: list[str] = Field(default_factory=list)
    hourly_rate: float | None = Field(default=None, gt=0.0)
    currency: str | None = Field(default=None, min_length=3, max_length=10)
    tax_rate_percent: float | None = Field(default=None, ge=0.0, le=50.0)
