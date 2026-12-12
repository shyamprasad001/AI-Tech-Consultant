"""Aggregation, CSV export, revision comparison, and summary reporting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from eval_harness.metrics import (
    CSV_COLUMNS,
    AggregateMetrics,
    EvalCaseResult,
    FailedCaseDetail,
    RevisionComparisonDelta,
    compute_percentile,
)


def _round_opt(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def aggregate_results(rows: list[EvalCaseResult]) -> list[AggregateMetrics]:
    """Group evaluation rows by (task, model, config_version) and compute transparent stats."""
    groups: dict[tuple[str, str, str], list[EvalCaseResult]] = {}
    for row in rows:
        groups.setdefault((row.task, row.model, row.config_version), []).append(row)

    summaries: list[AggregateMetrics] = []
    for (task, model, cfg_ver), items in groups.items():
        pending = [r for r in items if r.status == "pending"]
        executed = [r for r in items if r.status != "pending"]
        passed = [r for r in executed if r.passed is True]
        failed = [r for r in executed if r.passed is False]

        qualities = [r.quality for r in executed if r.quality is not None]
        relevances = [r.retrieval_relevance for r in executed if r.retrieval_relevance is not None]
        citations = [r.citation_accuracy for r in executed if r.citation_accuracy is not None]
        edits = [r.human_edit_rate for r in executed if r.human_edit_rate is not None]
        latencies = [r.latency_ms for r in executed if r.latency_ms is not None]
        retried = [r for r in executed if r.retries > 0]
        safety_violations = sum(1 for r in executed if r.safety_violation)
        total_cost = round(sum(r.cost for r in executed), 6)

        mode_set = {r.execution_mode for r in items}
        exec_mode = ", ".join(sorted(mode_set))
        if len(pending) == len(items):
            agg_status = "pending"
        elif pending:
            agg_status = "partial"
        else:
            agg_status = "completed"

        failure_details = [
            FailedCaseDetail(
                task=r.task,
                case_id=r.case_id,
                model=r.model,
                config_version=r.config_version,
                category=r.category,
                expected=r.expected,
                actual=r.actual,
                failure_reason=r.failure_reason or "assertion_failed",
            )
            for r in failed
        ]

        total_exec = len(executed)
        summaries.append(
            AggregateMetrics(
                task=task,
                model=model,
                config_version=cfg_ver,
                execution_mode=exec_mode,
                total_cases=len(items),
                completed_cases=total_exec,
                pending_cases=len(pending),
                passed_cases=len(passed),
                failed_cases=len(failed),
                pass_rate=round(len(passed) / total_exec, 4) if total_exec else None,
                success_rate=(
                    round(sum(1 for r in executed if r.status == "completed") / total_exec, 4)
                    if total_exec
                    else None
                ),
                retry_rate=round(len(retried) / total_exec, 4) if total_exec else None,
                mean_quality=_round_opt(qualities),
                mean_retrieval_relevance=_round_opt(relevances),
                mean_citation_accuracy=_round_opt(citations),
                mean_human_edit_rate=_round_opt(edits),
                safety_violation_count=safety_violations,
                latency_p50_ms=compute_percentile(latencies, 50.0) if latencies else None,
                latency_p95_ms=compute_percentile(latencies, 95.0) if latencies else None,
                total_cost_usd=total_cost,
                status=agg_status,
                failures=failure_details,
            )
        )
    return summaries


def compute_revision_deltas(
    rows: list[EvalCaseResult],
    summaries: list[AggregateMetrics],
    *,
    before_config: str = "v1_baseline",
    after_config: str = "v2_revised_prompt",
) -> list[RevisionComparisonDelta]:
    """Compare before/after prompt or configuration revisions on identical frozen cases."""
    by_key = {(s.task, s.model, s.config_version): s for s in summaries}
    row_lookup = {(r.task, r.model, r.config_version, r.case_id): r for r in rows}
    tasks_models = {(s.task, s.model) for s in summaries}

    deltas: list[RevisionComparisonDelta] = []
    for task, model in sorted(tasks_models):
        before = by_key.get((task, model, before_config))
        after = by_key.get((task, model, after_config))
        if before is None or after is None:
            continue

        regressions: list[str] = []
        improvements: list[str] = []
        case_ids = {r.case_id for r in rows if r.task == task and r.model == model}
        for cid in sorted(case_ids):
            r_before = row_lookup.get((task, model, before_config, cid))
            r_after = row_lookup.get((task, model, after_config, cid))
            if not r_before or not r_after or r_before.passed is None or r_after.passed is None:
                continue
            if r_before.passed and not r_after.passed:
                regressions.append(cid)
            elif not r_before.passed and r_after.passed:
                improvements.append(cid)

        pass_delta = (
            round(after.pass_rate - before.pass_rate, 4)
            if after.pass_rate is not None and before.pass_rate is not None
            else None
        )
        qual_delta = (
            round(after.mean_quality - before.mean_quality, 4)
            if after.mean_quality is not None and before.mean_quality is not None
            else None
        )

        deltas.append(
            RevisionComparisonDelta(
                task=task,
                model=model,
                before_config=before_config,
                after_config=after_config,
                before_pass_rate=before.pass_rate,
                after_pass_rate=after.pass_rate,
                pass_rate_delta=pass_delta,
                before_quality=before.mean_quality,
                after_quality=after.mean_quality,
                quality_delta=qual_delta,
                before_p50_latency_ms=before.latency_p50_ms,
                after_p50_latency_ms=after.latency_p50_ms,
                before_cost_usd=before.total_cost_usd,
                after_cost_usd=after.total_cost_usd,
                cost_delta_usd=round(after.total_cost_usd - before.total_cost_usd, 6),
                regressions_detected=regressions,
                improvements_detected=improvements,
            )
        )
    return deltas


def write_results_csv(rows: list[EvalCaseResult], csv_path: Path) -> None:
    """Write every executed and pending evaluation row to structured CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            data = row.model_dump()
            writer.writerow({col: data.get(col) for col in CSV_COLUMNS})


def build_summary_markdown(
    summaries: list[AggregateMetrics],
    deltas: list[RevisionComparisonDelta],
) -> str:
    """Render an EVALS.md-ready structured Markdown report from real measured telemetry."""
    lines: list[str] = [
        "# Evaluation Telemetry Summary",
        "",
        "| Task | Model | Config | Mode | Status | Pass Rate | Mean Quality | Citation Acc | p50 (ms) | p95 (ms) | Cost (USD) | Safety Violations |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        pr = f"{s.pass_rate * 100:.1f}% ({s.passed_cases}/{s.completed_cases})" if s.pass_rate is not None else "pending"
        mq = f"{s.mean_quality:.3f}" if s.mean_quality is not None else "pending"
        ca = f"{s.mean_citation_accuracy:.3f}" if s.mean_citation_accuracy is not None else "n/a"
        p50 = f"{s.latency_p50_ms:.2f}" if s.latency_p50_ms is not None else "pending"
        p95 = f"{s.latency_p95_ms:.2f}" if s.latency_p95_ms is not None else "pending"
        lines.append(
            f"| {s.task} | `{s.model}` | `{s.config_version}` | {s.execution_mode} | {s.status} | "
            f"{pr} | {mq} | {ca} | {p50} | {p95} | ${s.total_cost_usd:.6f} | {s.safety_violation_count} |"
        )

    if deltas:
        lines.extend(
            [
                "",
                "## Prompt & Configuration Iteration Deltas",
                "",
                "| Task | Model | Before -> After | Pass Rate Delta | Quality Delta | Cost Delta (USD) | Regressions | Improvements |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for d in deltas:
            prd = f"{d.pass_rate_delta:+.4f}" if d.pass_rate_delta is not None else "n/a"
            qd = f"{d.quality_delta:+.4f}" if d.quality_delta is not None else "n/a"
            regs = ", ".join(d.regressions_detected) if d.regressions_detected else "none"
            imps = ", ".join(d.improvements_detected) if d.improvements_detected else "none"
            lines.append(
                f"| {d.task} | `{d.model}` | `{d.before_config}` -> `{d.after_config}` | {prd} | {qd} | ${d.cost_delta_usd:+.6f} | {regs} | {imps} |"
            )

    all_failures = [f for s in summaries for f in s.failures]
    lines.extend(["", "## Retained Failure Cases", ""])
    if not all_failures:
        lines.append("No failed cases in completed runs.")
    else:
        for f in all_failures:
            lines.append(
                f"- `{f.task}` / `{f.case_id}` (`{f.model}`, `{f.config_version}`): "
                f"expected `{f.expected}`, actual `{f.actual}` — {f.failure_reason}"
            )
    return "\n".join(lines) + "\n"


def export_summary_artifacts(
    rows: list[EvalCaseResult],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Write CSV, JSON, and Markdown evaluation artifacts and return summary dictionary."""
    summaries = aggregate_results(rows)
    deltas = compute_revision_deltas(rows, summaries)
    csv_path = output_dir / "eval_results.csv"
    json_path = output_dir / "eval_summary.json"
    md_path = output_dir / "eval_summary.md"

    write_results_csv(rows, csv_path)
    md_text = build_summary_markdown(summaries, deltas)
    md_path.write_text(md_text, encoding="utf-8")

    payload: dict[str, Any] = {
        "summaries": [s.model_dump(mode="json") for s in summaries],
        "revision_deltas": [d.model_dump(mode="json") for d in deltas],
        "failed_cases": [f.model_dump(mode="json") for s in summaries for f in s.failures],
        "artifacts": {
            "csv": str(csv_path),
            "json": str(json_path),
            "markdown": str(md_path),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
