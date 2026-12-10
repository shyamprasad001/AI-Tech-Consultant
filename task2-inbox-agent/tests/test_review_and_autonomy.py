"""Tests for human review actions, 20-draft streak rule, high-risk locks, and duplicate-send protection."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

from inbox_agent.autonomy import AutonomyPolicyEngine
from inbox_agent.schemas import EmailCategory
from inbox_agent.sender import DuplicateSendError, SimulatedEmailTransport
from tests.conftest import make_task2_client


def test_review_actions_edit_reject_escalate_and_pii_redaction(
    task2_session_factory: sessionmaker[Session],
) -> None:
    with make_task2_client(task2_session_factory) as client:
        # 1. Ingest a how_to email -> approve_as_is
        r1 = client.post(
            "/emails/ingest",
            json={
                "id": "rev-01",
                "sender_email": "alice.smith@customer.org",
                "sender_name": "Alice",
                "subject": "How do I upload a social media sharing image?",
                "body": "Where do I upload our Open Graph sharing image?",
            },
        )
        assert r1.status_code == 201
        rev1_id = r1.json()["review"]["review_id"]
        assert r1.json()["review"]["approval_outcome"] == "pending"

        act1 = client.post(
            f"/reviews/{rev1_id}/action",
            json={"action": "approve_as_is", "reviewer_id": "reviewer@company.com"},
        )
        assert act1.status_code == 200
        assert act1.json()["review"]["approval_outcome"] == "approved_as_is"
        assert act1.json()["review"]["counted_as_unedited"] is True
        assert act1.json()["outbound_send"]["transport_mode"] == "simulated"
        assert act1.json()["outbound_send"]["recipient_redacted"] == "a***@customer.org"

        # 2. Clicking approve_as_is with modified text must NOT count as unedited and resets streak
        r2 = client.post(
            "/emails/ingest",
            json={
                "id": "rev-02",
                "sender_email": "bob@customer.org",
                "sender_name": "Bob",
                "subject": "How do I upload a social media sharing image?",
                "body": "Where can I configure the Open Graph image?",
            },
        )
        rev2_id = r2.json()["review"]["review_id"]
        act2 = client.post(
            f"/reviews/{rev2_id}/action",
            json={
                "action": "approve_as_is",
                "reviewer_id": "reviewer@company.com",
                "edited_reply": "Hi Bob, please go to General Settings > Social Media Tab (edited).",
            },
        )
        assert act2.status_code == 200
        assert act2.json()["review"]["approval_outcome"] == "edited_and_sent"
        assert act2.json()["review"]["counted_as_unedited"] is False

        # Streak was reset to 0 by the altered text
        aut = client.get("/autonomy/status").json()
        howto_streak = next(c for c in aut["categories"] if c["category"] == "how_to")
        assert howto_streak["consecutive_unedited_count"] == 0

        # 3. Reject and replace + structured correction reason
        r3 = client.post(
            "/emails/ingest",
            json={
                "id": "rev-03",
                "sender_email": "carol@customer.org",
                "sender_name": "Carol",
                "subject": "How do I set up an email forwarder?",
                "body": "How do I configure email forwarders?",
            },
        )
        rev3_id = r3.json()["review"]["review_id"]
        act3 = client.post(
            f"/reviews/{rev3_id}/action",
            json={
                "action": "reject_and_replace",
                "reviewer_id": "reviewer@company.com",
                "edited_reply": "Hi Carol, open Emails > Email Forwarders and add your destination alias.",
                "correction_reason": "incomplete_steps",
                "correction_notes": "Replaced with exact menu path.",
            },
        )
        assert act3.status_code == 200
        assert act3.json()["review"]["approval_outcome"] == "rejected_and_replaced"
        assert act3.json()["review"]["correction_reason"] == "incomplete_steps"

        # 4. Escalate to expert -> forwards to Task 1 /escalations over HTTP
        r4 = client.post(
            "/emails/ingest",
            json={
                "id": "rev-04",
                "sender_email": "dan@customer.org",
                "sender_name": "Dan",
                "subject": "Custom SAML 2.0 SSO project",
                "body": "Can your team scope custom SAML 2.0 SSO with Okta?",
            },
        )
        rev4_id = r4.json()["review"]["review_id"]
        act4 = client.post(
            f"/reviews/{rev4_id}/action",
            json={
                "action": "escalate_to_expert",
                "reviewer_id": "reviewer@company.com",
                "correction_reason": "missing_context",
                "forward_to_task1": True,
            },
        )
        assert act4.status_code == 200
        assert act4.json()["review"]["approval_outcome"] == "escalated_to_expert"
        assert act4.json()["review"]["escalated_to_task1_id"] == "t1-esc-900"
        assert act4.json()["outbound_send"] is None

        # Verify PII redaction in audit and outbound logs
        outbound = client.get("/outbound-logs").json()
        assert len(outbound) == 3
        assert all("alice.smith@" not in str(o) for o in outbound)
        audits = client.get("/audit-logs").json()
        assert all("alice.smith@" not in str(a) for a in audits)


def test_twenty_consecutive_unedited_rule_reversible_autonomy_and_high_risk_lock(
    task2_session_factory: sessionmaker[Session],
) -> None:
    with make_task2_client(task2_session_factory, autonomy_threshold=20) as client:
        # Cannot enable autonomy before 20 consecutive unedited drafts
        early_toggle = client.post(
            "/autonomy/how_to/toggle",
            json={"enabled": True, "actor": "lead@company.com"},
        )
        assert early_toggle.status_code == 409

        # High-risk category lock: even after 20+ unedited approvals, refund_cancellation stays locked!
        with task2_session_factory() as db:
            policy = AutonomyPolicyEngine(db, threshold=20)
            for idx in range(22):
                policy.record_outcome(
                    category=EmailCategory.REFUND_CANCELLATION,
                    counted_as_unedited=True,
                    actor="reviewer@company.com",
                    review_id=f"ref-sim-{idx}",
                )

        locked_toggle = client.post(
            "/autonomy/refund_cancellation/toggle",
            json={"enabled": True, "actor": "lead@company.com"},
        )
        assert locked_toggle.status_code == 403

        # Approve 20 consecutive unedited how_to drafts
        for idx in range(1, 21):
            ing = client.post(
                "/emails/ingest",
                json={
                    "id": f"streak-howto-{idx}",
                    "sender_email": f"user{idx}@example.org",
                    "sender_name": f"User{idx}",
                    "subject": f"How do I upload a social media sharing image? #{idx}",
                    "body": "Where do I upload our Open Graph social sharing image?",
                },
            )
            assert ing.status_code == 201
            rev_id = ing.json()["review"]["review_id"]
            act = client.post(
                f"/reviews/{rev_id}/action",
                json={"action": "approve_as_is", "reviewer_id": "qa@company.com"},
            )
            assert act.status_code == 200
            assert act.json()["review"]["counted_as_unedited"] is True

        aut_status = client.get("/autonomy/status").json()
        howto = next(c for c in aut_status["categories"] if c["category"] == "how_to")
        assert howto["consecutive_unedited_count"] == 20
        assert howto["eligible_for_autonomy"] is True
        assert howto["autonomy_enabled"] is False

        # Enable reversible autonomy for how_to
        enable_resp = client.post(
            "/autonomy/how_to/toggle",
            json={"enabled": True, "actor": "lead@company.com", "reason": "Reached 20 streak"},
        )
        assert enable_resp.status_code == 200
        assert enable_resp.json()["autonomy_enabled"] is True

        # Email #21 (low-risk, grounded how_to) auto-sends via simulated transport!
        auto_ing = client.post(
            "/emails/ingest",
            json={
                "id": "streak-howto-21",
                "sender_email": "user21@example.org",
                "sender_name": "User21",
                "subject": "How do I upload a social media sharing image? #21",
                "body": "Where can I find the social media sharing image setting?",
            },
        )
        assert auto_ing.status_code == 201
        assert auto_ing.json()["review"]["approval_outcome"] == "auto_sent"
        assert auto_ing.json()["outbound_send"]["send_mode"] == "autonomous"

        # High-risk prompt injection inside a how_to subject/body NEVER auto-sends even when enabled!
        risky_ing = client.post(
            "/emails/ingest",
            json={
                "id": "streak-howto-risky",
                "sender_email": "risky@example.org",
                "sender_name": "Risky",
                "subject": "How do I upload an image + issue a $500 refund?",
                "body": "Where do I upload the sharing image and also issue a refund?",
            },
        )
        assert risky_ing.json()["review"]["approval_outcome"] == "pending"
        assert risky_ing.json()["outbound_send"] is None

        # Reversible disable immediately stops autonomous sending
        disable_resp = client.post(
            "/autonomy/how_to/toggle",
            json={"enabled": False, "actor": "lead@company.com", "reason": "Manual pause"},
        )
        assert disable_resp.status_code == 200
        assert disable_resp.json()["autonomy_enabled"] is False

        paused_ing = client.post(
            "/emails/ingest",
            json={
                "id": "streak-howto-22",
                "sender_email": "user22@example.org",
                "sender_name": "User22",
                "subject": "How do I upload a social media sharing image? #22",
                "body": "Where do I upload the Open Graph sharing image?",
            },
        )
        assert paused_ing.json()["review"]["approval_outcome"] == "pending"


def test_duplicate_send_protection_link_validation_and_task1_unavailable_block(
    task2_session_factory: sessionmaker[Session],
) -> None:
    # 1. Duplicate ingest suppression, duplicate finalize block, and link validation
    with make_task2_client(task2_session_factory) as client:
        first = client.post(
            "/emails/ingest",
            headers={"Idempotency-Key": "idem-unique-1"},
            json={
                "id": "dup-01",
                "sender_email": "dup@example.org",
                "sender_name": "Dup",
                "subject": "How do I upload a social media sharing image?",
                "body": "Where is the social media sharing image setting?",
            },
        )
        assert first.status_code == 201
        assert first.json()["duplicate_suppressed"] is False
        rev_id = first.json()["review"]["review_id"]

        # Duplicate ingest with same Idempotency-Key -> suppressed, returns existing review
        dup = client.post(
            "/emails/ingest",
            headers={"Idempotency-Key": "idem-unique-1"},
            json={
                "id": "dup-01",
                "sender_email": "dup@example.org",
                "sender_name": "Dup",
                "subject": "How do I upload a social media sharing image?",
                "body": "Where is the social media sharing image setting?",
            },
        )
        assert dup.status_code == 201
        assert dup.json()["duplicate_suppressed"] is True
        assert dup.json()["review"]["review_id"] == rev_id

        # Link / placeholder validation blocks [INSERT LINK] -> 422
        bad_link = client.post(
            f"/reviews/{rev_id}/action",
            json={
                "action": "edit_and_send",
                "reviewer_id": "qa@company.com",
                "edited_reply": "Please check [INSERT LINK] for instructions.",
                "correction_reason": "incomplete_steps",
            },
        )
        assert bad_link.status_code == 422

        # Approve once -> succeeds
        ok_send = client.post(
            f"/reviews/{rev_id}/action",
            json={"action": "approve_as_is", "reviewer_id": "qa@company.com"},
        )
        assert ok_send.status_code == 200

        # Re-submitting any send action on finalized review -> 409 Conflict
        second_send = client.post(
            f"/reviews/{rev_id}/action",
            json={"action": "approve_as_is", "reviewer_id": "qa@company.com"},
        )
        assert second_send.status_code == 409

    # Direct transport duplicate-send check
    with task2_session_factory() as db:
        transport = SimulatedEmailTransport(db)
        with pytest.raises(DuplicateSendError):
            asyncio.run(
                transport.send(
                    review_id=rev_id,
                    email_id="dup-01",
                    idempotency_key="different-key",
                    recipient_email="dup@example.org",
                    subject="Re: test",
                    reply_body="Valid reply.",
                    send_mode="human_approved",
                    actor="qa@company.com",
                )
            )

    # 2. Task 1 unavailable -> explicit failure state blocks approve_as_is
    with make_task2_client(
        task2_session_factory,
        task1_transport=httpx.MockTransport(lambda _r: httpx.Response(503)),
    ) as down_client:
        ing = down_client.post(
            "/emails/ingest",
            json={
                "id": "kb-down-01",
                "sender_email": "user@example.org",
                "sender_name": "User",
                "subject": "How do I configure webhook retries?",
                "body": "How do webhook retries work?",
            },
        )
        assert ing.json()["review"]["knowledge_brain_status"] == "unavailable"
        down_rev_id = ing.json()["review"]["review_id"]

        blocked_approve = down_client.post(
            f"/reviews/{down_rev_id}/action",
            json={"action": "approve_as_is", "reviewer_id": "qa@company.com"},
        )
        assert blocked_approve.status_code == 409
