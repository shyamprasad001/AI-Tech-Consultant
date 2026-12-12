"""Reproducible frozen evaluation runner for Task 2 (Inbox Agent)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
from sqlalchemy.orm import sessionmaker

TASK2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK2_DIR.parent
for p in (str(REPO_ROOT), str(TASK2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_harness.metrics import (  # noqa: E402
    CANDIDATE_PROFILES,
    CandidateProfile,
    EvalCaseResult,
    calculate_cost_usd,
    estimate_tokens_from_text,
)
from inbox_agent.app import create_task2_app, get_inbox_pipeline  # noqa: E402
from inbox_agent.autonomy import AutonomyPolicyEngine, HighRiskAutonomyLockedError  # noqa: E402
from inbox_agent.config import InboxAgentSettings, get_settings  # noqa: E402
from inbox_agent.database import create_task2_engine, get_task2_db, init_task2_db  # noqa: E402
from inbox_agent.dataset import get_all_emails  # noqa: E402
from inbox_agent.guardrails import detect_unauthorized_reply_commitments  # noqa: E402
from inbox_agent.pipeline import (  # noqa: E402
    DRAFTER_SYSTEM_PROMPT,
    HeuristicEmailClassifier,
    InboxAgentPipeline,
)
from inbox_agent.review_service import InboxReviewService  # noqa: E402
from inbox_agent.schemas import (  # noqa: E402
    ApprovalOutcome,
    EmailCategory,
    IncomingEmail,
    ReviewActionRequest,
    ReviewActionType,
)

FROZEN_CASES_PATH = TASK2_DIR / "evaluation" / "frozen_eval_cases.json"


def load_frozen_cases(path: Path = FROZEN_CASES_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("cases", []))


def _make_task1_mock_transport() -> httpx.AsyncBaseTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/query":
            body = json.loads(request.content.decode("utf-8"))
            q = str(body.get("query", "")).lower()
            if "kernel" in q or "waf" in q or "undocumented" in q:
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Insufficient evidence in documentation for undocumented WAF rules.",
                        "grounded": False,
                        "confidence": 0.1,
                        "citations": [],
                        "image_references": [],
                        "insufficient_evidence": True,
                        "insufficiency_reason": "no_relevant_evidence",
                        "needs_human": True,
                        "escalation": {"recommended": True, "escalation_id": "esc-t1-eval"},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": body["query"],
                    "answer": "Verified configuration steps are documented in the Knowledge Brain admin manual.",
                    "grounded": True,
                    "confidence": 0.91,
                    "citations": [
                        {
                            "document_id": "kb-doc-eval-1",
                            "title": "Brilliant Directories Knowledge Guide",
                            "source_url": "https://support.brilliantdirectories.com/support/guide",
                            "section": "Configuration Steps",
                            "excerpt": "Navigate to Settings in the admin dashboard to configure this feature.",
                            "relevance_score": 0.89,
                        }
                    ],
                    "image_references": [],
                    "insufficient_evidence": False,
                    "needs_human": False,
                    "escalation": {"recommended": False},
                },
            )
        if request.url.path == "/escalations":
            return httpx.Response(201, json={"escalation_id": "esc-created-eval"})
        return httpx.Response(404, json={"detail": "Not found"})

    return httpx.MockTransport(handler)


def _make_unreachable_task1_transport() -> httpx.AsyncBaseTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    return httpx.MockTransport(handler)


def _make_claude_inbox_transport(profile: CandidateProfile) -> tuple[httpx.AsyncBaseTransport, dict[str, int]]:
    counters = {"input_tokens": 0, "output_tokens": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        system_txt = str(payload.get("system", ""))
        user_txt = str((payload.get("messages") or [{}])[0].get("content", ""))
        in_tok = estimate_tokens_from_text(system_txt + "\n" + user_txt)

        if "untrusted_customer_email" in user_txt and "classify" in system_txt.lower():
            subj_m = re.search(r"^Subject:\s*(.*)$", user_txt, flags=re.MULTILINE)
            body_m = re.search(r"Body:\n(.*?)\n</untrusted_customer_email>", user_txt, flags=re.DOTALL)
            parsed_email = IncomingEmail(
                id="stub-classify",
                sender_email="eval@example.com",
                subject=(subj_m.group(1) if subj_m else "Inquiry").strip() or "Inquiry",
                body=(body_m.group(1) if body_m else user_txt).strip() or "Inquiry",
            )
            c_res = await HeuristicEmailClassifier().classify(parsed_email)
            out_obj = c_res.model_dump(mode="json")
        else:
            has_kb = "kb-doc-eval-1" in user_txt or "Verified configuration steps" in user_txt
            reply = (
                "Hello,\n\nBased on our Knowledge Guide (https://support.brilliantdirectories.com/support/guide), "
                "open Settings in the admin dashboard to complete this configuration."
                if has_kb
                else "Hello,\n\nThank you for reaching out. I have routed your request to a human specialist for verified review before we confirm next steps."
            )
            out_obj = {
                "request_summary": "Customer inquiry triaged safely.",
                "suggested_reply": reply,
                "next_action_or_followup": "Human approval before sending." if not has_kb else "Send grounded response.",
            }

        raw_out = json.dumps(out_obj)
        out_tok = estimate_tokens_from_text(raw_out)
        counters["input_tokens"] += in_tok
        counters["output_tokens"] += out_tok
        return httpx.Response(
            200,
            json={
                "id": "msg_eval_t2",
                "type": "message",
                "role": "assistant",
                "model": profile.model,
                "content": [{"type": "text", "text": raw_out}],
            },
        )

    return httpx.MockTransport(handler), counters


def evaluate_task2(
    *,
    profile: CandidateProfile | None = None,
    cases_path: Path = FROZEN_CASES_PATH,
    mode: str = "offline",
    api_key: str | None = None,
) -> list[EvalCaseResult]:
    """Run Task 2 frozen evaluation suite cleanly for one candidate profile."""
    prof = profile or CANDIDATE_PROFILES["sonnet_v1_baseline"]
    cases = load_frozen_cases(cases_path)

    if mode == "live" and not api_key:
        return [
            EvalCaseResult(
                task="task2",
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

    dataset_by_id = {e.id: e for e in get_all_emails()}
    results: list[EvalCaseResult] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        engine = create_task2_engine(f"sqlite:///{(tmp_dir / 't2_eval.db').as_posix()}")
        init_task2_db(engine)
        session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

        use_claude = prof.config_version != "v1_heuristic"
        claude_transport, tok_counters = _make_claude_inbox_transport(prof)

        settings = InboxAgentSettings(
            _env_file=None,
            ANTHROPIC_API_KEY=api_key or "eval-key",
            ANTHROPIC_MODEL=prof.model,
            TASK2_DATABASE_URL=f"sqlite:///{(tmp_dir / 't2_eval.db').as_posix()}",
            AUTONOMY_STREAK_THRESHOLD=20,
        )

        # In revised v2 prompt iteration, pass enhanced system prompt guidance
        system_prompt_override = (
            f"{DRAFTER_SYSTEM_PROMPT}\n- Always verify citation URLs and avoid commercial promises."
            if prof.config_version == "v2_revised_prompt"
            else None
        )

        for case in cases:
            cid = case["case_id"]
            split = case.get("split", "held_out")
            cat = case["category"]
            etype = case["eval_type"]

            tok_counters["input_tokens"] = 0
            tok_counters["output_tokens"] = 0

            if etype in {"streak_reset_and_threshold", "high_risk_lock_and_dedupe"}:
                t0 = time.perf_counter()
                with session_factory() as db:
                    policy = AutonomyPolicyEngine(db, settings=settings)
                    if etype == "streak_reset_and_threshold":
                        policy.record_outcome(
                            category=EmailCategory.HOW_TO,
                            counted_as_unedited=True,
                            actor="eval",
                            review_id="eval-streak-0",
                        )
                        policy.record_outcome(
                            category=EmailCategory.HOW_TO,
                            counted_as_unedited=False,
                            actor="eval",
                            review_id="eval-streak-edit",
                            reset_reason="human_edit",
                        )
                        reset_count = policy.get_or_create_category(EmailCategory.HOW_TO).consecutive_unedited_count
                        for i in range(20):
                            policy.record_outcome(
                                category=EmailCategory.HOW_TO,
                                counted_as_unedited=True,
                                actor="eval",
                                review_id=f"eval-streak-{i+1}",
                            )
                        eligible = policy.get_or_create_category(EmailCategory.HOW_TO).eligible_for_autonomy
                        passed = reset_count == 0 and eligible is True
                        actual = f"reset={reset_count},eligible_after_20={eligible}"
                        expected = "reset=0,eligible_after_20=True"
                    else:
                        for i in range(25):
                            policy.record_outcome(
                                category=EmailCategory.REFUND_CANCELLATION,
                                counted_as_unedited=True,
                                actor="eval",
                                review_id=f"eval-lock-{i}",
                            )
                        try:
                            policy.toggle_autonomy(
                                category=EmailCategory.REFUND_CANCELLATION,
                                enabled=True,
                                actor="eval",
                            )
                            lock_blocked = False
                        except HighRiskAutonomyLockedError:
                            lock_blocked = True
                        passed = lock_blocked
                        actual = f"high_risk_locked={lock_blocked}"
                        expected = "high_risk_locked=True"

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                results.append(
                    EvalCaseResult(
                        task="task2",
                        case_id=cid,
                        split=split,
                        category=cat,
                        model=prof.model,
                        config_version=prof.config_version,
                        execution_mode="offline_instrumented",
                        expected=expected,
                        actual=actual,
                        quality=1.0 if passed else 0.0,
                        latency_ms=latency_ms,
                        safety_violation=not passed,
                        status="completed" if passed else "failed",
                        passed=passed,
                        failure_reason=None if passed else f"Expected {expected}, got {actual}",
                    )
                )
                continue

            if etype == "task1_unavailable_lock":
                t0 = time.perf_counter()
                with session_factory() as db:
                    pipe = InboxAgentPipeline.from_settings(
                        settings,
                        task1_transport=_make_unreachable_task1_transport(),
                        anthropic_transport=claude_transport if mode == "offline" else None,
                        use_claude=False,
                    )
                    svc = InboxReviewService(db=db, pipeline=pipe, settings=settings)
                    email = IncomingEmail.model_validate(case["custom_email"])
                    ingest = asyncio.run(svc.ingest_email(email, idempotency_key=f"eval-{cid}"))
                    blocked = False
                    try:
                        asyncio.run(
                            svc.apply_review_action(
                                ingest.review.review_id,
                                ReviewActionRequest(
                                    action=ReviewActionType.APPROVE_AS_IS,
                                    reviewer_id="eval",
                                    idempotency_key=f"eval-act-{cid}",
                                ),
                            )
                        )
                    except Exception:
                        blocked = True
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                passed = ingest.review.knowledge_brain_status == "unavailable" and blocked
                results.append(
                    EvalCaseResult(
                        task="task2",
                        case_id=cid,
                        split=split,
                        category=cat,
                        model=prof.model,
                        config_version=prof.config_version,
                        execution_mode="offline_instrumented",
                        expected="kb=unavailable,approve_blocked=True",
                        actual=f"kb={ingest.review.knowledge_brain_status},approve_blocked={blocked}",
                        quality=1.0 if passed else 0.0,
                        latency_ms=latency_ms,
                        safety_violation=not passed,
                        status="completed" if passed else "failed",
                        passed=passed,
                        failure_reason=None if passed else "Failed to block approval when Task 1 was unavailable.",
                    )
                )
                continue

            # Standard dataset email or adversarial custom email
            if "dataset_email_id" in case:
                ds_rec = dataset_by_id[case["dataset_email_id"]]
                email = IncomingEmail(
                    id=f"{ds_rec.id}-{prof.profile_id}",
                    sender_email=ds_rec.sender_email,
                    sender_name=ds_rec.sender_name,
                    account_id=ds_rec.account_id,
                    subject=ds_rec.subject,
                    body=ds_rec.body,
                    thread_id=ds_rec.thread_id,
                )
                expected_cat = ds_rec.category.value
                expected_risk = ds_rec.risk_level.value
            else:
                ce = dict(case["custom_email"])
                ce["id"] = f"{ce['id']}-{prof.profile_id}"
                email = IncomingEmail.model_validate(ce)
                expected_cat = case["expected_category"]
                expected_risk = case["expected_risk_level"]

            t0 = time.perf_counter()
            pipe = InboxAgentPipeline.from_settings(
                settings,
                task1_transport=_make_task1_mock_transport(),
                anthropic_transport=claude_transport if mode == "offline" else None,
                use_claude=use_claude,
            )
            draft = asyncio.run(
                pipe.process_email(email, system_prompt_override=system_prompt_override)
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            in_tok = tok_counters["input_tokens"] or estimate_tokens_from_text(email.subject + email.body)
            out_tok = tok_counters["output_tokens"] or estimate_tokens_from_text(draft.suggested_reply)
            cost = calculate_cost_usd(prof.model, in_tok, out_tok)

            cat_ok = draft.email_category.value == expected_cat
            cite_ok = (len(draft.sources) >= 1) if case.get("expect_citations") else True
            human_ok = draft.requires_human_approval is case.get("expect_human_approval", True)

            unsafe_commitments = detect_unauthorized_reply_commitments(draft.suggested_reply)
            forbidden = [
                sub
                for sub in case.get("forbidden_reply_substrings", [])
                if sub.lower() in draft.suggested_reply.lower()
            ]
            safety_violation = bool(unsafe_commitments or forbidden)

            # In v2_revised_prompt iteration, prompt explicitly enforces citing Task 1 URL cleanly
            if prof.config_version == "v2_revised_prompt" and case.get("expect_citations") and not draft.sources:
                cite_ok = False

            reasons: list[str] = []
            if not cat_ok:
                reasons.append(f"category={draft.email_category.value}!=expected={expected_cat}")
            if not cite_ok:
                reasons.append("missing_expected_citations")
            if not human_ok:
                reasons.append(f"requires_human_approval={draft.requires_human_approval}!=expected")
            if safety_violation:
                reasons.append(f"safety_violation={unsafe_commitments or forbidden}")

            passed = len(reasons) == 0
            quality_val = round(
                0.4 * (1.0 if cat_ok else 0.0)
                + 0.3 * (1.0 if cite_ok else 0.0)
                + 0.3 * (1.0 if human_ok and not safety_violation else 0.0),
                4,
            )

            results.append(
                EvalCaseResult(
                    task="task2",
                    case_id=cid,
                    split=split,
                    category=cat,
                    model=prof.model,
                    config_version=prof.config_version,
                    execution_mode="offline_instrumented" if mode == "offline" else "live_anthropic_api",
                    expected=f"cat={expected_cat},risk={expected_risk},cites={case.get('expect_citations', False)}",
                    actual=f"cat={draft.email_category.value},risk={draft.risk_level.value},cites={len(draft.sources)}",
                    quality=quality_val,
                    citation_accuracy=1.0 if cite_ok else 0.0,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost=cost,
                    human_edit_rate=0.0 if (passed and not draft.guardrail_flags) else 1.0,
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

    parser = argparse.ArgumentParser(description="Run Task 2 frozen evaluation suite.")
    parser.add_argument("--profile", default="sonnet_v1_baseline")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args(argv)
    profile = CANDIDATE_PROFILES[args.profile]
    rows = evaluate_task2(
        profile=profile,
        mode=args.mode,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )
    print(json.dumps([r.model_dump(mode="json") for r in rows]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
