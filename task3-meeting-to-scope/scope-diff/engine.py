"""Baseline scope comparison engine classifying follow-up diffs and recalculating estimates."""

from __future__ import annotations

from collections import Counter
import re
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agents.extractor import ClaudeScopeClient
from app.schemas import (
    EstimateDiffSummary,
    ExtractedRequirement,
    MeetingToScopePackage,
    RequirementStatus,
    ScopeChangeReport,
    ScopeDiffCategory,
    ScopeDiffItem,
)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "of", "on", "or", "the", "to", "with", "we", "our", "should", "must",
        "need", "want",
    }
)

OUT_OF_SCOPE_SIGNAL_PATTERN = re.compile(
    r"\b(rebuild\s+core\s+authentication|core\s+auth|billing\s+plan|ios\s+mobile\s+app|android\s+app|native\s+mobile\s+app|erp\s+migration|wordpress\s+migration|salesforce\s+crm|hipaa\s+baa|separate\s+portal)\b",
    re.IGNORECASE,
)

DIFF_SYSTEM_PROMPT = """You are a senior AI technical consultant reviewing changes between an APPROVED baseline Scope of Work and follow-up meeting requirements.

RULES:
1. Only summarize changes grounded in the provided diff items, source transcript references, and estimate deltas.
2. Highlight added, modified, removed, potentially_out_of_scope, and unresolved_conflicts (such as changed dates or contradictions) requiring human approval.
3. Never treat unapproved changes as already approved.

Return ONLY valid JSON:
{
  "summary": "concise executive summary of scope, timeline, and effort impact",
  "additional_impact_notes": {"diff_id": "concise note"}
}"""


class ClaudeDiffSummaryJSON(BaseModel):
    """Structured narrative summary returned by Claude for a baseline diff."""

    summary: str = Field(..., min_length=1)
    additional_impact_notes: dict[str, str] = Field(default_factory=dict)


@runtime_checkable
class ScopeDiffAnalyzerProtocol(Protocol):
    """Protocol implemented by deterministic and Claude baseline diff analyzers."""

    model_name: str

    async def compare(
        self,
        *,
        baseline_version_id: str,
        baseline_version_number: int,
        baseline_package: MeetingToScopePackage,
        revised_package: MeetingToScopePackage,
        followup_meeting_ids: list[str],
    ) -> ScopeChangeReport:
        ...


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS} or set(words)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _match_baseline_requirement(
    rev_req: ExtractedRequirement,
    baseline_reqs: list[ExtractedRequirement],
    already_matched_ids: set[str],
) -> ExtractedRequirement | None:
    # 1. Exact stable requirement_id match
    for base in baseline_reqs:
        if base.requirement_id == rev_req.requirement_id and base.requirement_id not in already_matched_ids:
            return base

    # 2. Topic + token Jaccard similarity match
    rev_toks = _tokens(rev_req.description)
    best_match: ExtractedRequirement | None = None
    best_score = 0.0
    for base in baseline_reqs:
        if base.requirement_id in already_matched_ids:
            continue
        score = _jaccard(rev_toks, _tokens(base.description))
        threshold = 0.35 if (rev_req.topic and rev_req.topic == base.topic) else 0.55
        if score >= threshold and score > best_score:
            best_score = score
            best_match = base

    return best_match


def _is_potentially_out_of_scope(
    req: ExtractedRequirement,
    baseline_package: MeetingToScopePackage,
) -> bool:
    if OUT_OF_SCOPE_SIGNAL_PATTERN.search(req.description):
        return True
    req_toks = _tokens(req.description)
    for excl in baseline_package.scope_of_work.exclusions:
        excl_toks = _tokens(excl)
        if len(req_toks & excl_toks) >= 3 and _jaccard(req_toks, excl_toks) >= 0.30:
            return True
    return False


def compute_estimate_diff(
    baseline_package: MeetingToScopePackage,
    revised_package: MeetingToScopePackage,
) -> EstimateDiffSummary:
    """Compute exact hour and pricing deltas plus affected deliverables/tasks."""
    base_est = baseline_package.estimates
    rev_est = revised_package.estimates
    base_price = baseline_package.proposal.effort_and_pricing
    rev_price = revised_package.proposal.effort_and_pricing

    base_tasks = {t.task_id: (t.title, t.low_hours, t.likely_hours, t.high_hours) for t in base_est.tasks}
    rev_tasks = {t.task_id: (t.title, t.low_hours, t.likely_hours, t.high_hours) for t in rev_est.tasks}

    affected_task_ids: list[str] = []
    affected_del_ids: set[str] = set()

    for tid, rev_sig in rev_tasks.items():
        if tid not in base_tasks or base_tasks[tid] != rev_sig:
            affected_task_ids.append(tid)
            del_id = tid.split("-", 2)
            if len(del_id) >= 2:
                affected_del_ids.add(f"{del_id[0]}-{del_id[1]}")

    for tid in base_tasks:
        if tid not in rev_tasks:
            affected_task_ids.append(tid)
            del_id = tid.split("-", 2)
            if len(del_id) >= 2:
                affected_del_ids.add(f"{del_id[0]}-{del_id[1]}")

    return EstimateDiffSummary(
        baseline_low_hours=base_est.total_low_hours,
        baseline_likely_hours=base_est.total_likely_hours,
        baseline_high_hours=base_est.total_high_hours,
        revised_low_hours=rev_est.total_low_hours,
        revised_likely_hours=rev_est.total_likely_hours,
        revised_high_hours=rev_est.total_high_hours,
        delta_low_hours=round(rev_est.total_low_hours - base_est.total_low_hours, 2),
        delta_likely_hours=round(rev_est.total_likely_hours - base_est.total_likely_hours, 2),
        delta_high_hours=round(rev_est.total_high_hours - base_est.total_high_hours, 2),
        baseline_likely_total=base_price.likely_total,
        revised_likely_total=rev_price.likely_total,
        delta_likely_total=round(rev_price.likely_total - base_price.likely_total, 2),
        currency=rev_price.currency,
        affected_deliverable_ids=sorted(affected_del_ids),
        affected_task_ids=affected_task_ids,
    )


class DeterministicScopeDiffAnalyzer:
    """Compares revised project scope & estimates strictly against the approved baseline."""

    def __init__(self, model_name: str = "deterministic-scope-diff") -> None:
        self.model_name = model_name

    async def compare(
        self,
        *,
        baseline_version_id: str,
        baseline_version_number: int,
        baseline_package: MeetingToScopePackage,
        revised_package: MeetingToScopePackage,
        followup_meeting_ids: list[str],
    ) -> ScopeChangeReport:
        base_reqs = baseline_package.project_view.requirements
        rev_reqs = revised_package.project_view.requirements

        matched_base_ids: set[str] = set()
        items: list[ScopeDiffItem] = []

        for rev_req in rev_reqs:
            base_match = _match_baseline_requirement(rev_req, base_reqs, matched_base_ids)
            if base_match is not None:
                matched_base_ids.add(base_match.requirement_id)

                if base_match.status != RequirementStatus.DROPPED and rev_req.status == RequirementStatus.DROPPED:
                    items.append(
                        ScopeDiffItem(
                            diff_id=f"diff-{len(items) + 1:02d}",
                            category=ScopeDiffCategory.REMOVED,
                            baseline_requirement_id=base_match.requirement_id,
                            followup_requirement_id=rev_req.requirement_id,
                            title="Dropped baseline requirement",
                            description=rev_req.description,
                            impact_notes=(
                                f"Previously '{base_match.status.value}' in baseline; dropped in follow-up."
                            ),
                            source_refs=[base_match.source_ref, *rev_req.additional_source_refs],
                        )
                    )
                    continue

                if rev_req.status in {RequirementStatus.UNCLEAR, RequirementStatus.DISPUTED} and base_match.status == RequirementStatus.CONFIRMED:
                    items.append(
                        ScopeDiffItem(
                            diff_id=f"diff-{len(items) + 1:02d}",
                            category=ScopeDiffCategory.UNRESOLVED_CONFLICTS,
                            baseline_requirement_id=base_match.requirement_id,
                            followup_requirement_id=rev_req.requirement_id,
                            title="Requirement status became unclear/disputed",
                            description=rev_req.description,
                            impact_notes="Requires human clarification before approval.",
                            source_refs=[base_match.source_ref, *rev_req.additional_source_refs],
                        )
                    )
                    continue

                followup_touched = any(
                    ref.meeting_id in followup_meeting_ids for ref in rev_req.additional_source_refs
                )
                changed = (
                    rev_req.description != base_match.description
                    or rev_req.priority != base_match.priority
                    or rev_req.status != base_match.status
                    or rev_req.acceptance_criteria != base_match.acceptance_criteria
                    or rev_req.dependencies != base_match.dependencies
                    or followup_touched
                )
                if changed:
                    items.append(
                        ScopeDiffItem(
                            diff_id=f"diff-{len(items) + 1:02d}",
                            category=ScopeDiffCategory.MODIFIED,
                            baseline_requirement_id=base_match.requirement_id,
                            followup_requirement_id=rev_req.requirement_id,
                            title="Modified / clarified requirement",
                            description=rev_req.description,
                            impact_notes=(
                                f"Status: {base_match.status.value} -> {rev_req.status.value}; "
                                f"Priority: {base_match.priority.value} -> {rev_req.priority.value}."
                            ),
                            source_refs=[base_match.source_ref, *rev_req.additional_source_refs],
                        )
                    )
            else:
                if rev_req.status == RequirementStatus.DROPPED:
                    continue

                if _is_potentially_out_of_scope(rev_req, baseline_package):
                    items.append(
                        ScopeDiffItem(
                            diff_id=f"diff-{len(items) + 1:02d}",
                            category=ScopeDiffCategory.POTENTIALLY_OUT_OF_SCOPE,
                            followup_requirement_id=rev_req.requirement_id,
                            title="Potentially out-of-scope follow-up request",
                            description=rev_req.description,
                            impact_notes=(
                                "Touches baseline exclusions or external product boundary; "
                                "requires clarification or separate quotation."
                            ),
                            source_refs=[rev_req.source_ref],
                        )
                    )
                else:
                    items.append(
                        ScopeDiffItem(
                            diff_id=f"diff-{len(items) + 1:02d}",
                            category=ScopeDiffCategory.ADDED,
                            followup_requirement_id=rev_req.requirement_id,
                            title="New requirement added in follow-up",
                            description=rev_req.description,
                            impact_notes=(
                                f"Added in {rev_req.source_ref.meeting_id} "
                                f"(priority={rev_req.priority.value}, inferred={rev_req.is_inferred})."
                            ),
                            source_refs=[rev_req.source_ref],
                        )
                    )
                    if rev_req.status in {RequirementStatus.UNCLEAR, RequirementStatus.DISPUTED}:
                        items.append(
                            ScopeDiffItem(
                                diff_id=f"diff-{len(items) + 1:02d}",
                                category=ScopeDiffCategory.UNRESOLVED_CONFLICTS,
                                followup_requirement_id=rev_req.requirement_id,
                                title="New requirement has unresolved ambiguity",
                                description=rev_req.description,
                                impact_notes="Needs clarification prior to baseline approval.",
                                source_refs=[rev_req.source_ref],
                            )
                        )

        # Any active baseline requirement omitted entirely in revised view -> removed
        for base_req in base_reqs:
            if base_req.requirement_id not in matched_base_ids and base_req.status != RequirementStatus.DROPPED:
                items.append(
                    ScopeDiffItem(
                        diff_id=f"diff-{len(items) + 1:02d}",
                        category=ScopeDiffCategory.REMOVED,
                        baseline_requirement_id=base_req.requirement_id,
                        title="Baseline requirement omitted in revision",
                        description=base_req.description,
                        impact_notes="No longer present in revised scope; confirm intentional removal.",
                        source_refs=[base_req.source_ref],
                    )
                )

        # Timeline / date changes or new contradictions -> unresolved_conflicts for human resolution
        prev_date = baseline_package.project_view.current_target_date
        rev_date = revised_package.project_view.current_target_date
        if prev_date != rev_date:
            date_refs = [
                chg.source_ref
                for chg in revised_package.project_view.scope_changes
                if chg.source_ref.meeting_id in followup_meeting_ids
            ]
            items.append(
                ScopeDiffItem(
                    diff_id=f"diff-{len(items) + 1:02d}",
                    category=ScopeDiffCategory.UNRESOLVED_CONFLICTS,
                    title="Delivery date change requires approval",
                    description=f"Expected delivery date changed from {prev_date} to {rev_date}.",
                    impact_notes="Revised milestone schedule requires explicit human sign-off.",
                    source_refs=date_refs[:2],
                )
            )

        base_ctr_topics = {c.topic for c in baseline_package.project_view.contradictions}
        for ctr in revised_package.project_view.contradictions:
            if ctr.topic not in base_ctr_topics or any(
                ref.meeting_id in followup_meeting_ids for ref in ctr.source_refs
            ):
                items.append(
                    ScopeDiffItem(
                        diff_id=f"diff-{len(items) + 1:02d}",
                        category=ScopeDiffCategory.UNRESOLVED_CONFLICTS,
                        title=f"Contradiction flagged: {ctr.topic}",
                        description=ctr.summary,
                        impact_notes=ctr.clarifying_question,
                        source_refs=ctr.source_refs,
                    )
                )

        est_diff = compute_estimate_diff(baseline_package, revised_package)
        counts = dict(Counter(item.category.value for item in items))
        summary = (
            f"Compared follow-up ({', '.join(followup_meeting_ids)}) against approved baseline "
            f"{baseline_version_id} (v{baseline_version_number}): "
            f"added={counts.get('added', 0)}, modified={counts.get('modified', 0)}, "
            f"removed={counts.get('removed', 0)}, "
            f"potentially_out_of_scope={counts.get('potentially_out_of_scope', 0)}, "
            f"unresolved_conflicts={counts.get('unresolved_conflicts', 0)}. "
            f"Likely hours delta: {est_diff.delta_likely_hours:+.1f}h "
            f"({est_diff.currency} {est_diff.delta_likely_total:+,.2f})."
        )

        return ScopeChangeReport(
            project_id=revised_package.project_view.project_id,
            baseline_version_id=baseline_version_id,
            baseline_version_number=baseline_version_number,
            baseline_meeting_ids=list(baseline_package.project_view.meeting_ids),
            followup_meeting_ids=followup_meeting_ids,
            items=items,
            counts_by_category=counts,
            previous_target_date=prev_date,
            revised_target_date=rev_date,
            estimate_diff=est_diff,
            summary=summary,
            model_used=self.model_name,
        )


class ClaudeScopeDiffAnalyzer:
    """Claude-backed diff reviewer enriching baseline comparison summaries."""

    def __init__(self, client: ClaudeScopeClient) -> None:
        self.client = client
        self.model_name = client.model_name
        self._deterministic = DeterministicScopeDiffAnalyzer(model_name=client.model_name)

    async def compare(
        self,
        *,
        baseline_version_id: str,
        baseline_version_number: int,
        baseline_package: MeetingToScopePackage,
        revised_package: MeetingToScopePackage,
        followup_meeting_ids: list[str],
    ) -> ScopeChangeReport:
        report = await self._deterministic.compare(
            baseline_version_id=baseline_version_id,
            baseline_version_number=baseline_version_number,
            baseline_package=baseline_package,
            revised_package=revised_package,
            followup_meeting_ids=followup_meeting_ids,
        )
        prompt = f"ScopeChangeReport:\n{report.model_dump_json(indent=2)}"
        raw = await self.client.extract_json(
            system_prompt=DIFF_SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        parsed = ClaudeDiffSummaryJSON.model_validate(raw)
        updated_items = [
            item.model_copy(
                update={
                    "impact_notes": parsed.additional_impact_notes.get(
                        item.diff_id, item.impact_notes
                    )
                }
            )
            for item in report.items
        ]
        return report.model_copy(
            update={
                "items": updated_items,
                "summary": parsed.summary,
                "model_used": self.model_name,
            }
        )
