"""Granular engineering task hour estimator with three-point ranges and uncertainty."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agents.extractor import ClaudeScopeClient
from app.schemas import (
    EstimatedTask,
    EstimationBreakdown,
    FeasibilityCategory,
    FeasibilityReport,
    ScopeDeliverable,
    ScopeOfWorkDocument,
    TaskCategory,
)

ESTIMATOR_SYSTEM_PROMPT = """You are a principal software architect creating granular three-point engineering hour estimates.

RULES:
1. Break deliverables into granular tasks across: requirements_design, backend, frontend, integrations_error_handling, testing_qa, deployment_docs.
2. Always satisfy low_hours <= likely_hours <= high_hours.
3. Keep existing_configuration tasks lean; give potential_custom_development and needs_clarification tasks realistic wider low-to-high uncertainty spreads.
4. State explicit reasoning, comparable_context, assumptions, dependencies, and uncertainty_notes whenever details or external APIs are unverified.

Return ONLY valid JSON matching EstimationTasksJSON."""

# (low, likely, high) hour templates per feasibility category and engineering discipline
EFFORT_TEMPLATES: dict[FeasibilityCategory, dict[TaskCategory, tuple[float, float, float]]] = {
    FeasibilityCategory.EXISTING_CONFIGURATION: {
        TaskCategory.REQUIREMENTS_DESIGN: (0.5, 1.0, 2.0),
        TaskCategory.BACKEND: (0.5, 1.0, 2.0),
        TaskCategory.FRONTEND: (0.5, 1.0, 2.5),
        TaskCategory.INTEGRATIONS_ERROR_HANDLING: (0.5, 0.5, 1.0),
        TaskCategory.TESTING_QA: (1.0, 1.5, 3.0),
        TaskCategory.DEPLOYMENT_DOCS: (0.5, 1.0, 1.5),
    },
    FeasibilityCategory.EXISTING_FEATURE_WITH_LIMITATION: {
        TaskCategory.REQUIREMENTS_DESIGN: (1.5, 2.5, 4.0),
        TaskCategory.BACKEND: (2.0, 4.0, 7.0),
        TaskCategory.FRONTEND: (2.0, 3.5, 6.0),
        TaskCategory.INTEGRATIONS_ERROR_HANDLING: (1.0, 2.0, 4.0),
        TaskCategory.TESTING_QA: (2.0, 3.0, 5.0),
        TaskCategory.DEPLOYMENT_DOCS: (1.0, 1.5, 2.5),
    },
    FeasibilityCategory.POTENTIAL_CUSTOM_DEVELOPMENT: {
        TaskCategory.REQUIREMENTS_DESIGN: (2.0, 4.0, 7.0),
        TaskCategory.BACKEND: (6.0, 10.0, 18.0),
        TaskCategory.FRONTEND: (4.0, 7.0, 12.0),
        TaskCategory.INTEGRATIONS_ERROR_HANDLING: (3.0, 6.0, 12.0),
        TaskCategory.TESTING_QA: (3.0, 5.0, 9.0),
        TaskCategory.DEPLOYMENT_DOCS: (1.5, 2.5, 4.0),
    },
    FeasibilityCategory.NEEDS_CLARIFICATION: {
        TaskCategory.REQUIREMENTS_DESIGN: (2.0, 4.0, 8.0),
        TaskCategory.BACKEND: (2.0, 5.0, 12.0),
        TaskCategory.FRONTEND: (2.0, 4.0, 10.0),
        TaskCategory.INTEGRATIONS_ERROR_HANDLING: (1.0, 3.0, 8.0),
        TaskCategory.TESTING_QA: (2.0, 4.0, 8.0),
        TaskCategory.DEPLOYMENT_DOCS: (1.0, 1.5, 3.0),
    },
}

DISCIPLINE_LABELS: dict[TaskCategory, str] = {
    TaskCategory.REQUIREMENTS_DESIGN: "Requirements & technical design",
    TaskCategory.BACKEND: "Backend logic & data persistence",
    TaskCategory.FRONTEND: "Frontend UI & responsive layout",
    TaskCategory.INTEGRATIONS_ERROR_HANDLING: "Integrations, retries & error handling",
    TaskCategory.TESTING_QA: "Automated & acceptance testing",
    TaskCategory.DEPLOYMENT_DOCS: "Staging rollout & runbook documentation",
}


class EstimationTasksJSON(BaseModel):
    """Structured task list returned by Claude estimator."""

    tasks: list[EstimatedTask] = Field(..., min_length=1)
    uncertainty_summary: str = Field(..., min_length=1)


@runtime_checkable
class TaskEstimatorProtocol(Protocol):
    """Protocol implemented by deterministic and Claude task estimators."""

    model_name: str

    async def estimate(
        self,
        sow: ScopeOfWorkDocument,
        feasibility: FeasibilityReport,
    ) -> EstimationBreakdown:
        ...


class DeterministicTaskEstimator:
    """Produces three-point task estimates across all 6 disciplines per deliverable."""

    def __init__(self, model_name: str = "deterministic-task-estimator") -> None:
        self.model_name = model_name

    async def estimate(
        self,
        sow: ScopeOfWorkDocument,
        feasibility: FeasibilityReport,
    ) -> EstimationBreakdown:
        feas_map = {item.requirement_id: item for item in feasibility.items}
        tasks: list[EstimatedTask] = []
        has_unverified = False

        for deliverable in sow.deliverables:
            feas_cat = deliverable.feasibility_category
            template = EFFORT_TEMPLATES[feas_cat]
            linked_feas = [
                feas_map[rid] for rid in deliverable.linked_requirement_ids if rid in feas_map
            ]
            needs_verif = (
                feas_cat == FeasibilityCategory.NEEDS_CLARIFICATION
                or any(f.requires_expert_verification for f in linked_feas)
            )
            if needs_verif:
                has_unverified = True

            confidence: Literal["high", "medium", "low"] = (
                "low"
                if feas_cat == FeasibilityCategory.NEEDS_CLARIFICATION or needs_verif
                else (
                    "high"
                    if feas_cat == FeasibilityCategory.EXISTING_CONFIGURATION
                    else "medium"
                )
            )

            for discipline in TaskCategory:
                low, likely, high = template[discipline]
                # Widen contingency if external dependencies exist on integration tasks
                if (
                    deliverable.dependencies
                    and discipline == TaskCategory.INTEGRATIONS_ERROR_HANDLING
                ):
                    low = round(low + 1.0, 2)
                    likely = round(likely + 2.0, 2)
                    high = round(high + 4.0, 2)

                uncertainty_note = None
                if needs_verif or deliverable.dependencies:
                    reasons: list[str] = []
                    if needs_verif:
                        reasons.append("pending product/expert clarification")
                    if deliverable.dependencies:
                        reasons.append(
                            f"dependent on external provider(s): {', '.join(deliverable.dependencies)}"
                        )
                    uncertainty_note = "Provisional range due to " + " and ".join(reasons) + "."

                tasks.append(
                    EstimatedTask(
                        task_id=f"{deliverable.deliverable_id}-{discipline.value}",
                        deliverable_id=deliverable.deliverable_id,
                        title=f"{deliverable.title}: {DISCIPLINE_LABELS[discipline]}",
                        category=discipline,
                        low_hours=low,
                        likely_hours=likely,
                        high_hours=high,
                        reasoning=(
                            f"Sized for '{feas_cat.value}' feasibility classification on {deliverable.deliverable_id}."
                        ),
                        comparable_context=(
                            f"Benchmark: standard {feas_cat.value.replace('_', ' ')} {discipline.value.replace('_', '/')} slice."
                        ),
                        assumptions=[
                            "Staging environment and admin access are available before implementation.",
                            *([f"External credentials for {', '.join(deliverable.dependencies)} delivered on time."] if deliverable.dependencies else []),
                        ],
                        dependencies=list(deliverable.dependencies),
                        confidence_level=confidence,
                        uncertainty_notes=uncertainty_note,
                    )
                )

        total_low = round(sum(t.low_hours for t in tasks), 2)
        total_likely = round(sum(t.likely_hours for t in tasks), 2)
        total_high = round(sum(t.high_hours for t in tasks), 2)

        uncertainty_summary = (
            "Estimates are provisional three-point ranges; unverified requirements or external "
            "dependencies widen the high-end contingency."
            if has_unverified or any(d.dependencies for d in sow.deliverables)
            else "All deliverables grounded in Task 1 documentation; standard QA contingency applied."
        )

        return EstimationBreakdown(
            project_id=sow.project_id,
            tasks=tasks,
            total_low_hours=total_low,
            total_likely_hours=total_likely,
            total_high_hours=total_high,
            has_unverified_assumptions=has_unverified,
            uncertainty_summary=uncertainty_summary,
            model_used=self.model_name,
        )


class ClaudeTaskEstimator:
    """Claude-backed task estimator with strict three-point math and range validation."""

    def __init__(self, client: ClaudeScopeClient) -> None:
        self.client = client
        self.model_name = client.model_name
        self._deterministic = DeterministicTaskEstimator(model_name=client.model_name)

    async def estimate(
        self,
        sow: ScopeOfWorkDocument,
        feasibility: FeasibilityReport,
    ) -> EstimationBreakdown:
        baseline = await self._deterministic.estimate(sow, feasibility)
        prompt = (
            f"ScopeOfWorkDocument:\n{sow.model_dump_json(indent=2)}\n\n"
            f"FeasibilityReport:\n{feasibility.model_dump_json(indent=2)}\n\n"
            f"Baseline Tasks Reference:\n{baseline.model_dump_json(indent=2)}"
        )
        raw = await self.client.extract_json(
            system_prompt=ESTIMATOR_SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        parsed = EstimationTasksJSON.model_validate(raw)

        total_low = round(sum(t.low_hours for t in parsed.tasks), 2)
        total_likely = round(sum(t.likely_hours for t in parsed.tasks), 2)
        total_high = round(sum(t.high_hours for t in parsed.tasks), 2)
        has_unverified = baseline.has_unverified_assumptions or any(
            t.confidence_level == "low" or bool(t.uncertainty_notes) for t in parsed.tasks
        )

        return EstimationBreakdown(
            project_id=sow.project_id,
            tasks=parsed.tasks,
            total_low_hours=total_low,
            total_likely_hours=total_likely,
            total_high_hours=total_high,
            has_unverified_assumptions=has_unverified,
            uncertainty_summary=parsed.uncertainty_summary,
            model_used=self.model_name,
        )
