"""Typed evaluation schemas, transparent cost calculation, and percentile metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Transparent per-1M-token USD rates for Claude candidate models."""

    model_name: str
    input_per_1m_usd: float
    output_per_1m_usd: float


MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    "claude-sonnet-4-20250514": ModelPricing(
        model_name="claude-sonnet-4-20250514",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
    ),
    "claude-3-5-haiku-20241022": ModelPricing(
        model_name="claude-3-5-haiku-20241022",
        input_per_1m_usd=0.80,
        output_per_1m_usd=4.00,
    ),
}


@dataclass(frozen=True, slots=True)
class CandidateProfile:
    """Candidate model + prompt/config version evaluated across frozen suites."""

    profile_id: str
    model: str
    config_version: str
    description: str


CANDIDATE_PROFILES: dict[str, CandidateProfile] = {
    "sonnet_v1_baseline": CandidateProfile(
        profile_id="sonnet_v1_baseline",
        model="claude-sonnet-4-20250514",
        config_version="v1_baseline",
        description="Baseline Claude Sonnet 4 with v1 prompts and default hybrid retrieval.",
    ),
    "haiku_v1_fast": CandidateProfile(
        profile_id="haiku_v1_fast",
        model="claude-3-5-haiku-20241022",
        config_version="v1_fast_tier",
        description="Secondary lower-cost/faster Claude 3.5 Haiku tier with identical v1 tasks.",
    ),
    "sonnet_v2_revised": CandidateProfile(
        profile_id="sonnet_v2_revised",
        model="claude-sonnet-4-20250514",
        config_version="v2_revised_prompt",
        description="Revised prompt/retrieval configuration for measurable before/after comparison.",
    ),
}


def estimate_tokens_from_text(text: str) -> int:
    """Deterministic character-to-token approximation when running offline stubs."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def calculate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute transparent token cost in USD using the published per-model rate table."""
    pricing = MODEL_PRICING_TABLE.get(model)
    if pricing is None:
        return 0.0
    cost = (input_tokens * pricing.input_per_1m_usd + output_tokens * pricing.output_per_1m_usd) / 1_000_000.0
    return round(cost, 6)


def compute_percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (p50, p95, etc.) on non-empty numeric values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    val = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return round(val, 3)


CSV_COLUMNS: tuple[str, ...] = (
    "task",
    "case_id",
    "split",
    "category",
    "model",
    "config_version",
    "execution_mode",
    "expected",
    "actual",
    "quality",
    "retrieval_relevance",
    "citation_accuracy",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "cost",
    "retries",
    "human_edit_rate",
    "safety_violation",
    "status",
    "passed",
    "failure_reason",
)


class EvalCaseResult(BaseModel):
    """Single executed (or explicitly pending) frozen evaluation case result."""

    task: str
    case_id: str
    split: str = "held_out"
    category: str
    model: str
    config_version: str
    execution_mode: Literal["offline_instrumented", "live_anthropic_api", "pending"] = (
        "offline_instrumented"
    )
    expected: str
    actual: str
    quality: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieval_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost: float = Field(default=0.0, ge=0.0)
    retries: int = Field(default=0, ge=0)
    human_edit_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    safety_violation: bool = False
    status: Literal["completed", "failed", "pending"] = "completed"
    passed: bool | None = None
    failure_reason: str | None = None


class FailedCaseDetail(BaseModel):
    """Explicit failure record retained verbatim in summaries."""

    task: str
    case_id: str
    model: str
    config_version: str
    category: str
    expected: str
    actual: str
    failure_reason: str


class AggregateMetrics(BaseModel):
    """Summary metrics for one (task, model, config_version) run."""

    task: str
    model: str
    config_version: str
    execution_mode: str
    total_cases: int
    completed_cases: int
    pending_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float | None = None
    success_rate: float | None = None
    retry_rate: float | None = None
    mean_quality: float | None = None
    mean_retrieval_relevance: float | None = None
    mean_citation_accuracy: float | None = None
    mean_human_edit_rate: float | None = None
    safety_violation_count: int = 0
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    total_cost_usd: float = 0.0
    status: Literal["completed", "pending", "partial"] = "completed"
    failures: list[FailedCaseDetail] = Field(default_factory=list)


class RevisionComparisonDelta(BaseModel):
    """Measured before/after delta between baseline and revised config/prompt."""

    task: str
    model: str
    before_config: str
    after_config: str
    before_pass_rate: float | None
    after_pass_rate: float | None
    pass_rate_delta: float | None
    before_quality: float | None
    after_quality: float | None
    quality_delta: float | None
    before_p50_latency_ms: float | None
    after_p50_latency_ms: float | None
    before_cost_usd: float
    after_cost_usd: float
    cost_delta_usd: float
    regressions_detected: list[str] = Field(default_factory=list)
    improvements_detected: list[str] = Field(default_factory=list)
