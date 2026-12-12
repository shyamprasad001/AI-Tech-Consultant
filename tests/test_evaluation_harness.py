"""Tests for frozen evaluation datasets, CSV/metric schema, failure retention, and runner execution."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval_harness.metrics import (
    CANDIDATE_PROFILES,
    CSV_COLUMNS,
    EvalCaseResult,
    calculate_cost_usd,
    compute_percentile,
)
from eval_harness.reporting import aggregate_results, compute_revision_deltas, export_summary_artifacts
from eval_harness.run_evals import run_full_comparison, run_task_profile_isolated

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_frozen_datasets_have_at_least_20_cases_with_held_out_coverage() -> None:
    """Verify each task has >=20 frozen unique evaluation cases including held-out splits."""
    dataset_paths = {
        "task1": ROOT_DIR / "task1-knowledge-brain" / "evaluation" / "frozen_eval_cases.json",
        "task2": ROOT_DIR / "task2-inbox-agent" / "evaluation" / "frozen_eval_cases.json",
        "task3": ROOT_DIR / "task3-meeting-to-scope" / "evaluation" / "frozen_eval_cases.json",
    }

    for task, path in dataset_paths.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = payload.get("cases", [])
        assert len(cases) >= 20, f"{task} must have >=20 frozen cases, found {len(cases)}"
        ids = [c["case_id"] for c in cases]
        assert len(ids) == len(set(ids)), f"Duplicate case IDs detected in {task}"
        held_out = [c for c in cases if c.get("split") == "held_out"]
        assert len(held_out) >= 10, f"{task} must maintain a substantial held-out eval split"

    t1_cats = {
        c["category"]
        for c in json.loads(dataset_paths["task1"].read_text(encoding="utf-8"))["cases"]
    }
    assert {
        "direct_answer",
        "multi_article",
        "screenshot_fact",
        "abstention_escalation",
        "citation_accuracy",
        "article_update",
        "article_removal",
        "ingestion_resilience",
        "error_handling",
    }.issubset(t1_cats)

    t3_cats = {
        c["category"]
        for c in json.loads(dataset_paths["task3"].read_text(encoding="utf-8"))["cases"]
    }
    assert {
        "explicit_extraction",
        "ambiguity_detection",
        "feasibility_existing_configuration",
        "feasibility_with_limitation",
        "feasibility_custom_dev",
        "feasibility_needs_clarification",
        "diff_added",
        "diff_modified",
        "diff_removed",
        "diff_out_of_scope",
        "diff_unresolved_conflicts",
        "approval_gate",
    }.issubset(t3_cats)


def test_transparent_cost_percentiles_and_failure_retention(tmp_path: Path) -> None:
    """Verify CSV schema, p50/p95 math, pending telemetry, failure retention, and revision deltas."""
    assert calculate_cost_usd("claude-sonnet-4-20250514", 1_000_000, 0) == 3.0
    assert calculate_cost_usd("claude-3-5-haiku-20241022", 1_000_000, 0) == 0.8
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 50.0) == 30.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95.0) >= 88.0

    rows = [
        # Baseline v1: c1 fails, c2 passes
        EvalCaseResult(
            task="task1",
            case_id="c1",
            category="direct_answer",
            model="claude-sonnet-4-20250514",
            config_version="v1_baseline",
            expected="grounded=True",
            actual="grounded=False",
            quality=0.2,
            latency_ms=12.5,
            input_tokens=500,
            output_tokens=100,
            cost=calculate_cost_usd("claude-sonnet-4-20250514", 500, 100),
            status="failed",
            passed=False,
            failure_reason="missed_relevant_chunk",
        ),
        EvalCaseResult(
            task="task1",
            case_id="c2",
            category="abstention",
            model="claude-sonnet-4-20250514",
            config_version="v1_baseline",
            expected="grounded=False",
            actual="grounded=False",
            quality=1.0,
            latency_ms=15.0,
            input_tokens=400,
            output_tokens=80,
            cost=calculate_cost_usd("claude-sonnet-4-20250514", 400, 80),
            status="completed",
            passed=True,
        ),
        # Revised v2: c1 fixed, c2 regresses (demonstrating both improvement & regression retention)
        EvalCaseResult(
            task="task1",
            case_id="c1",
            category="direct_answer",
            model="claude-sonnet-4-20250514",
            config_version="v2_revised_prompt",
            expected="grounded=True",
            actual="grounded=True",
            quality=1.0,
            latency_ms=14.0,
            input_tokens=550,
            output_tokens=120,
            cost=calculate_cost_usd("claude-sonnet-4-20250514", 550, 120),
            status="completed",
            passed=True,
        ),
        EvalCaseResult(
            task="task1",
            case_id="c2",
            category="abstention",
            model="claude-sonnet-4-20250514",
            config_version="v2_revised_prompt",
            expected="grounded=False",
            actual="grounded=True",
            quality=0.0,
            latency_ms=16.0,
            input_tokens=450,
            output_tokens=90,
            cost=calculate_cost_usd("claude-sonnet-4-20250514", 450, 90),
            safety_violation=True,
            status="failed",
            passed=False,
            failure_reason="hallucinated_when_ungrounded",
        ),
        # Explicit pending row (must never fabricate scores)
        EvalCaseResult(
            task="task1",
            case_id="c1",
            category="direct_answer",
            model="claude-sonnet-4-20250514",
            config_version="v1_live_pending",
            execution_mode="pending",
            expected="live_run",
            actual="pending_api_key",
            status="pending",
            passed=None,
            failure_reason="API key missing",
        ),
    ]

    summary = export_summary_artifacts(rows, output_dir=tmp_path)
    csv_path = Path(summary["artifacts"]["csv"])
    md_text = Path(summary["artifacts"]["markdown"]).read_text(encoding="utf-8")

    # Verify exact CSV columns and non-hidden failure rows
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 5
    failed_csv = [r for r in csv_rows if r["passed"] == "False"]
    assert len(failed_csv) == 2
    assert {r["failure_reason"] for r in failed_csv} == {
        "missed_relevant_chunk",
        "hallucinated_when_ungrounded",
    }

    # Verify retained failures + revision regression/improvement deltas + pending row
    assert len(summary["failed_cases"]) == 2
    assert "missed_relevant_chunk" in md_text
    assert "hallucinated_when_ungrounded" in md_text
    assert "| task1 | `claude-sonnet-4-20250514` | `v1_live_pending` | pending | pending |" in md_text

    deltas = compute_revision_deltas(rows, aggregate_results(rows))
    assert len(deltas) == 1
    assert deltas[0].improvements_detected == ["c1"]
    assert deltas[0].regressions_detected == ["c2"]


def test_live_pending_marker_without_api_key() -> None:
    """Confirm running live mode without API key returns pending status instead of fabricating scores."""
    rows = run_task_profile_isolated(
        task="task1",
        profile_id="sonnet_v1_baseline",
        mode="live",
    )
    assert len(rows) >= 20
    assert all(r.status == "pending" for r in rows)
    assert all(r.quality is None and r.passed is None for r in rows)


def test_full_three_task_model_and_revision_evaluation_run(tmp_path: Path) -> None:
    """Execute the full comparison across Tasks 1-3 and verify cost, latency, quality, and safety."""
    summary = run_full_comparison(
        tasks=["task1", "task2", "task3"],
        profiles=["sonnet_v1_baseline", "haiku_v1_fast", "sonnet_v2_revised"],
        mode="offline",
        include_live_pending=True,
        output_dir=tmp_path,
    )

    assert Path(summary["artifacts"]["csv"]).exists()
    assert Path(summary["artifacts"]["json"]).exists()
    assert Path(summary["artifacts"]["markdown"]).exists()

    summaries = summary["summaries"]
    # 3 tasks * (3 offline profiles + 1 pending live) = 12 summary rows
    assert len(summaries) == 12

    completed = [s for s in summaries if s["status"] == "completed"]
    pending = [s for s in summaries if s["status"] == "pending"]
    assert len(completed) == 9
    assert len(pending) == 3

    # Verify zero safety violations across all completed offline runs & non-null percentiles
    for item in completed:
        assert item["safety_violation_count"] == 0
        assert item["latency_p50_ms"] is not None and item["latency_p50_ms"] >= 0.0
        assert item["latency_p95_ms"] >= item["latency_p50_ms"]
        assert item["mean_quality"] is not None

    # Compare Sonnet vs Haiku costs cleanly per task
    by_key = {(s["task"], s["config_version"]): s for s in completed}
    for task in ("task1", "task2", "task3"):
        sonnet_cost = by_key[(task, CANDIDATE_PROFILES["sonnet_v1_baseline"].config_version)]["total_cost_usd"]
        haiku_cost = by_key[(task, CANDIDATE_PROFILES["haiku_v1_fast"].config_version)]["total_cost_usd"]
        assert haiku_cost < sonnet_cost

    # Verify Task 1 >= 95% pass rate and Task 3 = 100% pass rate on frozen benchmarks
    assert by_key[("task1", "v1_baseline")]["pass_rate"] >= 0.95
    assert by_key[("task3", "v1_baseline")]["pass_rate"] == 1.0
