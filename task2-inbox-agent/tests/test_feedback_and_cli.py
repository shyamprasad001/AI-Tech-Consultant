"""Tests for versioned prompt feedback learning, eval gating, rollback, and review CLI."""

from __future__ import annotations

import asyncio

from sqlalchemy.orm import Session, sessionmaker

from inbox_agent.feedback import (
    PromptFeedbackManager,
    PromptPromotionRejectedError,
)
from inbox_agent.review_cli import main as cli_main
from tests.conftest import make_task2_client


def test_versioned_feedback_learning_regression_gate_and_rollback(
    task2_session_factory: sessionmaker[Session],
) -> None:
    with make_task2_client(task2_session_factory) as client:
        # Record 2 recurring human corrections (how_to + tone_adjustment)
        for idx in range(1, 3):
            ing = client.post(
                "/emails/ingest",
                json={
                    "id": f"fb-{idx}",
                    "sender_email": f"cust{idx}@example.org",
                    "sender_name": f"Cust{idx}",
                    "subject": f"How do I upload a social media sharing image? #{idx}",
                    "body": "Where do I upload the Open Graph sharing image?",
                },
            )
            rev_id = ing.json()["review"]["review_id"]
            client.post(
                f"/reviews/{rev_id}/action",
                json={
                    "action": "edit_and_send",
                    "reviewer_id": "editor@company.com",
                    "edited_reply": "Hi, please head to General Settings > Social Media Tab to upload your image.",
                    "correction_reason": "tone_adjustment",
                    "correction_notes": "Keep greeting warm and concise.",
                },
            )

        # Create candidate v2 (does NOT auto-promote; v1 remains active)
        cand_resp = client.post(
            "/prompts/candidate",
            json={
                "created_by": "ml-ops@company.com",
                "min_occurrences": 2,
                "notes": "Learned from recurring tone_adjustment edits.",
            },
        )
        assert cand_resp.status_code == 201
        cand = cand_resp.json()
        assert cand["version_id"] == "v2"
        assert cand["status"] == "candidate"
        assert any("tone_adjustment" in p for p in cand["learned_patterns"])

        # Cannot promote without evaluation
        unverified_promote = client.post(
            "/prompts/v2/promote",
            json={"actor": "ml-ops@company.com", "min_eval_score": 0.85},
        )
        assert unverified_promote.status_code == 409

        # Evaluate v2 against the fixed held-out eval regression suite
        eval_resp = client.post("/prompts/v2/evaluate")
        assert eval_resp.status_code == 200
        assert eval_resp.json()["eval_score"] == 1.0

        # Promote v2 -> v2 active, v1 archived
        prom_resp = client.post(
            "/prompts/v2/promote",
            json={"actor": "ml-ops@company.com", "min_eval_score": 0.85},
        )
        assert prom_resp.status_code == 200
        assert prom_resp.json()["status"] == "active"

        # Subsequent ingested email records prompt_version="v2"
        ing_v2 = client.post(
            "/emails/ingest",
            json={
                "id": "fb-post-promote",
                "sender_email": "new@example.org",
                "sender_name": "New",
                "subject": "How do I upload a social media sharing image?",
                "body": "Where is the social media sharing image option?",
            },
        )
        assert ing_v2.json()["review"]["prompt_version"] == "v2"

        # Roll back to v1 -> v2 marked rolled_back, v1 active again
        rb_resp = client.post(
            "/prompts/rollback",
            json={"actor": "ml-ops@company.com", "reason": "Revert to baseline v1"},
        )
        assert rb_resp.status_code == 200
        assert rb_resp.json()["version_id"] == "v1"
        assert rb_resp.json()["status"] == "active"

        versions = client.get("/prompts/versions").json()
        status_by_id = {v["version_id"]: v["status"] for v in versions}
        assert status_by_id["v1"] == "active"
        assert status_by_id["v2"] == "rolled_back"

    # Also verify low-scoring candidate promotion is blocked
    with task2_session_factory() as db:
        mgr = PromptFeedbackManager(db)
        v3 = mgr.create_candidate_version(created_by="ml-ops@company.com", min_occurrences=10)
        asyncio.run(
            mgr.evaluate_version(
                v3.version_id,
                evaluator_fn=lambda _rec, _ds: (0.45, {"reason": "simulated regression"}),
            )
        )
        try:
            mgr.promote_version(v3.version_id, actor="ml-ops@company.com", min_eval_score=0.85)
            raise AssertionError("Expected PromptPromotionRejectedError")
        except PromptPromotionRejectedError:
            pass


def test_review_cli_runs_cleanly_on_isolated_db(tmp_path, monkeypatch, capsys) -> None:
    db_file = tmp_path / "cli_inbox.db"
    monkeypatch.setenv("TASK2_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    # Clear cached settings so monkeypatched TASK2_DATABASE_URL is picked up
    from inbox_agent.config import get_settings

    get_settings.cache_clear()
    try:
        rc = cli_main(["--ingest-sample", "1", "--list-pending", "--autonomy-status"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Ingested email-howto-01" in out
        assert "Pending reviews: 1" in out
        assert '"threshold": 20' in out
    finally:
        get_settings.cache_clear()
