"""Unified multi-task, multi-model, and prompt-revision evaluation runner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from dotenv import load_dotenv

from eval_harness.metrics import CANDIDATE_PROFILES, EvalCaseResult
from eval_harness.reporting import export_summary_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval_harness" / "results"

TASK_WORKERS: dict[str, Path] = {
    "task1": REPO_ROOT / "task1-knowledge-brain" / "evaluation" / "run_eval.py",
    "task2": REPO_ROOT / "task2-inbox-agent" / "inbox_agent" / "eval_runner.py",
    "task3": REPO_ROOT / "task3-meeting-to-scope" / "evaluation" / "run_eval.py",
}


def run_task_profile_isolated(
    *,
    task: str,
    profile_id: str,
    mode: str = "offline",
) -> list[EvalCaseResult]:
    """Execute one (task, profile) evaluation in an isolated subprocess to avoid package collisions."""
    script_path = TASK_WORKERS[task]
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_path), "--profile", profile_id, "--mode", mode],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Evaluation worker failed for {task}/{profile_id} ({proc.returncode}):\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    raw_rows = json.loads(proc.stdout)
    return [EvalCaseResult.model_validate(item) for item in raw_rows]


def run_full_comparison(
    *,
    tasks: list[str] | None = None,
    profiles: list[str] | None = None,
    mode: str = "offline",
    include_live_pending: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run selected tasks & model/config profiles and export CSV/JSON/Markdown telemetry."""
    selected_tasks = tasks or ["task1", "task2", "task3"]
    selected_profiles = profiles or [
        "sonnet_v1_baseline",
        "haiku_v1_fast",
        "sonnet_v2_revised",
    ]

    all_rows: list[EvalCaseResult] = []
    for task in selected_tasks:
        for profile_id in selected_profiles:
            all_rows.extend(
                run_task_profile_isolated(task=task, profile_id=profile_id, mode=mode)
            )
        if include_live_pending:
            has_key = bool(
                os.environ.get("ANTHROPIC_API_KEY")
                and os.environ.get("ANTHROPIC_API_KEY") != "your_anthropic_api_key_here"
            )
            if not has_key:
                pending_rows = run_task_profile_isolated(
                    task=task,
                    profile_id="sonnet_v1_baseline",
                    mode="live",
                )
                for pr in pending_rows:
                    pr.config_version = "v1_live_pending"
                all_rows.extend(pending_rows)

    return export_summary_artifacts(all_rows, output_dir=output_dir)


def main(argv: list[str] | None = None) -> int:
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    parser = argparse.ArgumentParser(
        description="Run reproducible multi-model & prompt-revision evaluation suite across Tasks 1-3.",
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=["task1", "task2", "task3"],
        help="Task(s) to evaluate (defaults to all three).",
    )
    parser.add_argument(
        "--profile",
        action="append",
        choices=list(CANDIDATE_PROFILES.keys()),
        help="Candidate model/config profile(s) to compare.",
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Run instrumented offline deterministic mode or live Anthropic API.",
    )
    parser.add_argument(
        "--include-live-pending",
        action="store_true",
        help="Record live Anthropic checks as explicit 'pending' rows when ANTHROPIC_API_KEY is unset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV, JSON, and Markdown evaluation artifacts.",
    )
    args = parser.parse_args(argv)

    summary = run_full_comparison(
        tasks=args.task,
        profiles=args.profile,
        mode=args.mode,
        include_live_pending=args.include_live_pending,
        output_dir=args.output_dir,
    )
    print(f"CSV report:      {summary['artifacts']['csv']}")
    print(f"JSON summary:    {summary['artifacts']['json']}")
    print(f"Markdown table:  {summary['artifacts']['markdown']}")
    for s in summary["summaries"]:
        pr = f"{s['pass_rate'] * 100:.1f}%" if s["pass_rate"] is not None else "pending"
        print(
            f"- {s['task']} | {s['model']} ({s['config_version']}) | status={s['status']} "
            f"| pass={pr} ({s['passed_cases']}/{s['completed_cases']}) "
            f"| p50={s['latency_p50_ms']}ms | cost=${s['total_cost_usd']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
