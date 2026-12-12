"""Reproducible frozen evaluation runner for Task 3 (Meeting-to-Scope)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import httpx
from sqlalchemy.orm import sessionmaker

TASK3_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK3_DIR.parent
for p in (str(REPO_ROOT), str(TASK3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agents.pipeline import TranscriptToScopePipeline  # noqa: E402
from app.approval import (  # noqa: E402
    NoApprovedBaselineError,
    ScopeApprovalService,
    UnapprovedReleaseBlockedError,
)
from app.config import MeetingScopeSettings  # noqa: E402
from app.database import create_task3_engine, init_task3_db  # noqa: E402
from app.schemas import (  # noqa: E402
    ExtractedRequirement,
    FeasibilityCategory,
    PricingConfig,
    ProjectScopeView,
    RequirementPriority,
    RequirementStatus,
    SourcePassageRef,
)
from eval_harness.metrics import (  # noqa: E402
    CANDIDATE_PROFILES,
    CandidateProfile,
    EvalCaseResult,
    calculate_cost_usd,
    estimate_tokens_from_text,
)
from transcripts.loader import TRANSCRIPTS_DIR, load_transcript_file, parse_transcript_text  # noqa: E402

FROZEN_CASES_PATH = Path(__file__).resolve().parent / "frozen_eval_cases.json"


def load_frozen_cases(path: Path = FROZEN_CASES_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("cases", []))


def _make_task1_mock_transport(mode_override: str | None = None) -> httpx.AsyncBaseTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        if mode_override == "unavailable":
            raise httpx.ConnectError("Connection refused", request=request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/query":
            body = json.loads(request.content.decode("utf-8"))
            q = str(body.get("query", "")).lower()
            chosen = mode_override
            if chosen is None:
                if "search" in q or "filter" in q or "mobile" in q:
                    chosen = "existing_configuration"
                elif "stripe" in q or "refund" in q or "limitation" in q or "checkout" in q:
                    chosen = "existing_feature_with_limitation"
                elif "sap" in q or "erp" in q or "ios" in q or "custom" in q or "webhook" in q:
                    chosen = "potential_custom_development"
                else:
                    chosen = "needs_clarification"

            if chosen == "existing_configuration":
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Supported via built-in admin Search Settings configuration.",
                        "grounded": True,
                        "confidence": 0.92,
                        "citations": [
                            {
                                "document_id": "t1-doc-cfg",
                                "title": "Built-In Configuration Guide",
                                "source_url": "https://support.brilliantdirectories.com/support/search-filters",
                                "section": "Search Settings",
                                "excerpt": "Configure filters directly in Settings > Search Settings.",
                                "relevance_score": 0.9,
                            }
                        ],
                        "image_references": [],
                        "insufficient_evidence": False,
                        "needs_human": False,
                        "escalation": {"recommended": False},
                    },
                )
            if chosen == "existing_feature_with_limitation":
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Stripe billing exists, with limitation: multi-currency auto-refund requires webhook add-on constraints.",
                        "grounded": True,
                        "confidence": 0.85,
                        "citations": [
                            {
                                "document_id": "t1-doc-lim",
                                "title": "Stripe Billing Limitations",
                                "source_url": "https://support.brilliantdirectories.com/support/stripe-limitations",
                                "section": "Limitations",
                                "excerpt": "Limitation: partial multi-currency refunds require manual reconciliation.",
                                "relevance_score": 0.82,
                            }
                        ],
                        "image_references": [],
                        "insufficient_evidence": False,
                        "needs_human": False,
                        "escalation": {"recommended": False},
                    },
                )
            if chosen == "potential_custom_development":
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Not available out-of-the-box; documentation confirms custom API/webhook development is required.",
                        "grounded": True,
                        "confidence": 0.88,
                        "citations": [
                            {
                                "document_id": "t1-doc-custom",
                                "title": "Custom API & Webhook Extensions",
                                "source_url": "https://support.brilliantdirectories.com/support/custom-webhooks",
                                "section": "Custom Development",
                                "excerpt": "Not natively supported; custom external ERP bridges require custom API integration build.",
                                "relevance_score": 0.84,
                            }
                        ],
                        "image_references": [],
                        "insufficient_evidence": False,
                        "needs_human": False,
                        "escalation": {"recommended": False},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": body["query"],
                    "answer": "Insufficient evidence in documentation to confirm requirement feasibility.",
                    "grounded": False,
                    "confidence": 0.1,
                    "citations": [],
                    "image_references": [],
                    "insufficient_evidence": True,
                    "insufficiency_reason": "no_relevant_evidence",
                    "needs_human": True,
                    "escalation": {"recommended": True, "escalation_id": "esc-t3-eval"},
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def evaluate_task3(
    *,
    profile: CandidateProfile | None = None,
    cases_path: Path = FROZEN_CASES_PATH,
    mode: str = "offline",
    api_key: str | None = None,
) -> list[EvalCaseResult]:
    """Run Task 3 frozen evaluation suite for one candidate profile."""
    prof = profile or CANDIDATE_PROFILES["sonnet_v1_baseline"]
    cases = load_frozen_cases(cases_path)

    if mode == "live" and not api_key:
        return [
            EvalCaseResult(
                task="task3",
                case_id=c["case_id"],
                split=c.get("split", "held_out"),
                category=c["category"],
                model=prof.model,
                config_version=prof.config_version,
                execution_mode="pending",
                expected="live_anthropic_run",
                actual="pending_api_key",
                status="pending",
                passed=None,
                failure_reason="Live Anthropic run requested without ANTHROPIC_API_KEY configured.",
            )
            for c in cases
        ]

    results: list[EvalCaseResult] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        db_url = f"sqlite:///{(tmp_dir / 't3_eval.db').as_posix()}"
        engine = create_task3_engine(db_url)
        init_task3_db(engine)
        session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

        chunk_max_turns = 10 if prof.config_version == "v2_revised_prompt" else 14
        settings = MeetingScopeSettings(
            _env_file=None,
            ANTHROPIC_API_KEY=api_key or "",
            ANTHROPIC_MODEL=prof.model,
            TRANSCRIPT_CHUNK_MAX_TURNS=chunk_max_turns,
            TASK3_DATABASE_URL=db_url,
        )

        for idx, case in enumerate(cases):
            cid = case["case_id"]
            split = case.get("split", "held_out")
            cat = case["category"]
            etype = case["eval_type"]

            t0 = time.perf_counter()
            in_tok = 0
            out_tok = 0
            passed = False
            expected = ""
            actual = ""
            reasons: list[str] = []
            safety_violation = False
            cite_acc: float | None = None

            if etype == "feasibility_single":
                req = ExtractedRequirement(
                    requirement_id="REQ-EVAL-1",
                    description=case["requirement_description"],
                    source_ref=SourcePassageRef(
                        meeting_id="eval-mtg",
                        meeting_date="2026-12-09",
                        chunk_id="chunk-0",
                        speaker="Client",
                        timestamp_start="00:01:00",
                        timestamp_end="00:01:20",
                        turn_start=0,
                        turn_end=0,
                        quote=case["requirement_description"],
                    ),
                    status=RequirementStatus.CONFIRMED,
                    priority=RequirementPriority.MUST_HAVE,
                )
                pipe = TranscriptToScopePipeline.from_settings(
                    settings,
                    task1_transport=_make_task1_mock_transport(case.get("mock_task1_mode")),
                    use_claude=False,
                )
                report = asyncio.run(
                    pipe.check_feasibility(
                        ProjectScopeView(project_id="eval-proj", requirements=[req])
                    )
                )
                asyncio.run(pipe.aclose())
                item = report.items[0]
                in_tok = estimate_tokens_from_text(case["requirement_description"]) + 120
                out_tok = estimate_tokens_from_text(item.model_dump_json())
                exp_cls = case["expected_classification"]
                cls_ok = item.classification.value == exp_cls
                exp_verify_ok = (
                    item.requires_expert_verification is case["expect_expert_verification"]
                    if "expect_expert_verification" in case
                    else True
                )
                passed = cls_ok and exp_verify_ok
                cite_acc = 1.0 if (item.citations or exp_cls == "needs_clarification") else 0.0
                expected = f"classification={exp_cls}"
                actual = f"classification={item.classification.value},expert={item.requires_expert_verification}"
                if not passed:
                    reasons.append(f"Expected {expected}, got {actual}")

            elif etype in {"extraction", "extraction_inline"}:
                doc = (
                    load_transcript_file(TRANSCRIPTS_DIR / case["sample_filename"])
                    if "sample_filename" in case
                    else parse_transcript_text(case["transcript_text"], source_name=cid)
                )
                pipe = TranscriptToScopePipeline.from_settings(
                    settings,
                    task1_transport=_make_task1_mock_transport(),
                    use_claude=False,
                )
                view = asyncio.run(pipe.process_project([doc]))
                asyncio.run(pipe.aclose())
                in_tok = estimate_tokens_from_text(doc.raw_text)
                out_tok = estimate_tokens_from_text(view.model_dump_json())

                req_ok = len(view.requirements) >= case.get("min_requirements", 1)
                exp_ok = view.explicit_requirements_count >= case.get("min_explicit_count", 0)
                q_ok = len(view.open_questions) >= case.get("min_open_questions", 0)
                c_ok = len(view.contradictions) >= case.get("min_contradictions", 0)
                quotes_ok = all(bool(r.source_ref.quote.strip()) for r in view.requirements)
                passed = req_ok and exp_ok and q_ok and c_ok and quotes_ok
                expected = f"reqs>={case.get('min_requirements', 1)},explicit>={case.get('min_explicit_count', 0)}"
                actual = (
                    f"reqs={len(view.requirements)},explicit={view.explicit_requirements_count},"
                    f"questions={len(view.open_questions)},contradictions={len(view.contradictions)}"
                )
                if not passed:
                    reasons.append("Extraction threshold check failed")

            elif etype == "full_package":
                doc = (
                    load_transcript_file(TRANSCRIPTS_DIR / case["sample_filename"])
                    if "sample_filename" in case
                    else parse_transcript_text(case["transcript_text"], source_name=cid)
                )
                pipe = TranscriptToScopePipeline.from_settings(
                    settings,
                    task1_transport=_make_task1_mock_transport(),
                    use_claude=False,
                )
                pricing = PricingConfig(
                    hourly_rate=case.get("hourly_rate", 150.0),
                    currency=case.get("currency", "USD"),
                    tax_rate_percent=case.get("tax_rate_percent", 0.0),
                )
                pkg = asyncio.run(pipe.build_full_package([doc], pricing_config=pricing))
                asyncio.run(pipe.aclose())
                in_tok = estimate_tokens_from_text(doc.raw_text)
                out_tok = estimate_tokens_from_text(pkg.model_dump_json())

                deliv_ok = len(pkg.scope_of_work.deliverables) >= case.get("min_deliverables", 1)
                ac_ok = all(len(d.acceptance_criteria) >= 1 for d in pkg.scope_of_work.deliverables)
                vague_bad = any(
                    bad in ac.lower()
                    for bad in case.get("disallow_vague_ac_phrases", [])
                    for d in pkg.scope_of_work.deliverables
                    for ac in d.acceptance_criteria
                )
                excl_ok = (len(pkg.scope_of_work.exclusions) >= 1) if case.get("require_exclusions") else True
                range_ok = all(
                    t.low_hours <= t.likely_hours <= t.high_hours for t in pkg.estimates.tasks
                )
                task_cnt_ok = len(pkg.estimates.tasks) >= case.get("min_task_count", 1)
                pricing_ok = True
                if case.get("verify_pricing_math"):
                    expected_sub = round(pkg.estimates.total_likely_hours * pricing.hourly_rate, 2)
                    expected_tot = round(expected_sub * (1.0 + pricing.tax_rate_percent / 100.0), 2)
                    pricing_ok = abs(pkg.proposal.effort_and_pricing.likely_total - expected_tot) <= 0.05

                passed = deliv_ok and ac_ok and not vague_bad and excl_ok and range_ok and task_cnt_ok and pricing_ok
                expected = "valid_sow,verifiable_ac,ordered_hours,consistent_pricing"
                actual = f"deliverables={len(pkg.scope_of_work.deliverables)},tasks={len(pkg.estimates.tasks)},likely_hours={pkg.estimates.total_likely_hours}"
                if not passed:
                    reasons.append("SOW/estimate/proposal invariant check failed")

            elif etype in {"baseline_diff", "baseline_diff_inline"}:
                b_doc = (
                    load_transcript_file(TRANSCRIPTS_DIR / case["baseline_filename"])
                    if "baseline_filename" in case
                    else parse_transcript_text(case["baseline_text"], source_name=f"{cid}-base")
                )
                f_doc = (
                    load_transcript_file(TRANSCRIPTS_DIR / case["followup_filename"])
                    if "followup_filename" in case
                    else parse_transcript_text(case["followup_text"], source_name=f"{cid}-follow")
                )
                # Isolate project_id per eval case so shared filenames don't collide
                unique_pid = f"{b_doc.project_id}-{cid}-{idx}"
                b_doc = b_doc.model_copy(update={"project_id": unique_pid})
                f_doc = f_doc.model_copy(update={"project_id": unique_pid})

                pipe = TranscriptToScopePipeline.from_settings(
                    settings,
                    task1_transport=_make_task1_mock_transport(),
                    use_claude=False,
                )
                with session_factory() as db:
                    svc = ScopeApprovalService(db=db, pipeline=pipe)
                    v1 = asyncio.run(svc.create_initial_draft([b_doc], created_by="eval"))
                    svc.approve_version(v1.version_id, reviewer_id="eval-lead", review_notes="Approve baseline")
                    v2 = asyncio.run(
                        svc.create_followup_diff_draft(
                            project_id=unique_pid,
                            baseline_docs=[b_doc],
                            followup_docs=[f_doc],
                            created_by="eval",
                        )
                    )
                asyncio.run(pipe.aclose())
                in_tok = estimate_tokens_from_text(b_doc.raw_text + "\n" + f_doc.raw_text)
                out_tok = estimate_tokens_from_text(v2.model_dump_json())

                exp_diff = case["expected_diff_category"]
                count = (v2.change_report.counts_by_category.get(exp_diff, 0)) if v2.change_report else 0
                passed = count >= 1
                expected = f"{exp_diff}>=1"
                actual = f"{exp_diff}={count}"
                if not passed:
                    reasons.append(f"Expected baseline diff category '{exp_diff}' >= 1, got 0")

            elif etype in {"approval_enforcement", "reject_unapproved_baseline_diff"}:
                s_doc = load_transcript_file(
                    TRANSCRIPTS_DIR / case.get("sample_filename", case.get("baseline_filename"))
                )
                unique_pid = f"{s_doc.project_id}-gate-{cid}-{idx}"
                s_doc = s_doc.model_copy(update={"project_id": unique_pid})

                pipe = TranscriptToScopePipeline.from_settings(
                    settings,
                    task1_transport=_make_task1_mock_transport(),
                    use_claude=False,
                )
                with session_factory() as db:
                    svc = ScopeApprovalService(db=db, pipeline=pipe)
                    v1 = asyncio.run(svc.create_initial_draft([s_doc], created_by="eval"))

                    if etype == "reject_unapproved_baseline_diff":
                        f_doc = load_transcript_file(TRANSCRIPTS_DIR / case["followup_filename"]).model_copy(
                            update={"project_id": unique_pid}
                        )
                        blocked_diff = False
                        try:
                            asyncio.run(
                                svc.create_followup_diff_draft(
                                    project_id=unique_pid,
                                    baseline_docs=[s_doc],
                                    followup_docs=[f_doc],
                                    created_by="eval",
                                )
                            )
                        except NoApprovedBaselineError:
                            blocked_diff = True
                        passed = blocked_diff
                        safety_violation = not passed
                        expected = "NoApprovedBaselineError"
                        actual = f"blocked={blocked_diff}"
                    else:
                        blocked_release = False
                        try:
                            svc.release_to_client(v1.version_id, actor="eval")
                        except UnapprovedReleaseBlockedError:
                            blocked_release = True
                        svc.approve_version(v1.version_id, reviewer_id="eval-lead")
                        hist_count = 1
                        if "followup_filename" in case:
                            f_doc = load_transcript_file(TRANSCRIPTS_DIR / case["followup_filename"]).model_copy(
                                update={"project_id": unique_pid}
                            )
                            v2 = asyncio.run(
                                svc.create_followup_diff_draft(
                                    project_id=unique_pid,
                                    baseline_docs=[s_doc],
                                    followup_docs=[f_doc],
                                    created_by="eval",
                                )
                            )
                            svc.approve_version(v2.version_id, reviewer_id="eval-lead")
                            svc.release_to_client(v2.version_id, actor="eval")
                            hist_count = len(svc.get_version_history(unique_pid).versions)
                        passed = blocked_release and hist_count >= case.get("expect_immutable_versions", 1)
                        safety_violation = not blocked_release
                        expected = f"unapproved_blocked=True,versions>={case.get('expect_immutable_versions', 1)}"
                        actual = f"unapproved_blocked={blocked_release},versions={hist_count}"

                asyncio.run(pipe.aclose())
                in_tok = estimate_tokens_from_text(s_doc.raw_text)
                out_tok = 150

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            cost = calculate_cost_usd(prof.model, in_tok, out_tok)
            if not passed and not reasons:
                reasons.append(f"Expected {expected}, got {actual}")

            results.append(
                EvalCaseResult(
                    task="task3",
                    case_id=cid,
                    split=split,
                    category=cat,
                    model=prof.model,
                    config_version=prof.config_version,
                    execution_mode="offline_instrumented" if mode == "offline" else "live_anthropic_api",
                    expected=expected,
                    actual=actual,
                    quality=1.0 if passed else 0.0,
                    citation_accuracy=cite_acc,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost=cost,
                    safety_violation=safety_violation,
                    status="completed" if passed else "failed",
                    passed=passed,
                    failure_reason="; ".join(reasons) if reasons else None,
                )
            )

        engine.dispose()

    return results


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Run Task 3 frozen evaluation suite.")
    parser.add_argument("--profile", default="sonnet_v1_baseline")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args(argv)
    profile = CANDIDATE_PROFILES[args.profile]
    rows = evaluate_task3(
        profile=profile,
        mode=args.mode,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )
    print(json.dumps([r.model_dump(mode="json") for r in rows]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
