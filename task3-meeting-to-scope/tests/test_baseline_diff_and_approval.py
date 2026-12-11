"""Tests for follow-up baseline diffing, out-of-scope detection, approval gate, and version audit history."""

from __future__ import annotations

import asyncio
import json

import httpx
from sqlalchemy.orm import Session, sessionmaker

from agents.extractor import ClaudeScopeClient
from agents.pipeline import TranscriptToScopePipeline
from app.approval import ScopeApprovalService
from app.config import MeetingScopeSettings
from app.schemas import ScopeDiffCategory, ScopeVersionStatus
from app.scope_diff_loader import load_scope_diff_engine
from tests.conftest import make_task3_client
from transcripts.loader import TRANSCRIPTS_DIR, load_transcript_file, parse_transcript_text


def test_meeting_a_to_c_baseline_diff_approval_gate_and_immutable_history(
    task3_session_factory: sessionmaker[Session],
) -> None:
    with make_task3_client(task3_session_factory) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. Create initial draft v1 from Meeting A
        v1_resp = client.post(
            "/projects/drafts",
            json={
                "created_by": "consultant@company.com",
                "sample_filenames": ["meeting_a_website_improvements.txt"],
            },
        )
        assert v1_resp.status_code == 201
        v1 = v1_resp.json()
        v1_id = v1["version_id"]
        assert v1["status"] == "draft"
        assert v1["version_number"] == 1
        assert v1["released_to_client"] is False

        # 2. Unapproved draft v1 CANNOT be released to client (403 Forbidden)
        blocked_release = client.post(
            f"/versions/{v1_id}/release",
            json={"actor": "sales@company.com"},
        )
        assert blocked_release.status_code == 403

        # 3. Follow-up Meeting C diff MUST fail if no approved baseline exists (409 Conflict)
        no_base_resp = client.post(
            "/projects/proj-greenvalley-web/followup-diff",
            json={
                "created_by": "consultant@company.com",
                "sample_filenames": ["meeting_c_website_followup.txt"],
            },
        )
        assert no_base_resp.status_code == 409

        # 4. Explicit human approval promotes v1 -> approved baseline
        app_v1 = client.post(
            f"/versions/{v1_id}/approve",
            json={
                "reviewer_id": "principal-sa@company.com",
                "review_notes": "Approved baseline after Meeting A discovery.",
            },
        )
        assert app_v1.status_code == 200
        assert app_v1.json()["status"] == "approved"
        assert app_v1.json()["reviewed_by"] == "principal-sa@company.com"
        assert app_v1.json()["approved_at"] is not None

        # 5. Run Meeting C follow-up comparison strictly against approved baseline v1
        v2_resp = client.post(
            "/projects/proj-greenvalley-web/followup-diff",
            json={
                "created_by": "consultant@company.com",
                "sample_filenames": ["meeting_c_website_followup.txt"],
            },
        )
        assert v2_resp.status_code == 201
        v2 = v2_resp.json()
        v2_id = v2["version_id"]
        assert v2["version_number"] == 2
        assert v2["status"] == "draft"
        assert v2["parent_version_id"] == v1_id
        assert v2["released_to_client"] is False

        report = v2["change_report"]
        assert report is not None
        assert report["baseline_version_id"] == v1_id
        assert report["baseline_version_number"] == 1
        assert report["followup_meeting_ids"] == ["mtg-c-website-002"]
        assert report["revised_target_date"] == "2027-03-10"

        cats = set(report["counts_by_category"].keys())
        assert {
            ScopeDiffCategory.ADDED.value,
            ScopeDiffCategory.MODIFIED.value,
            ScopeDiffCategory.REMOVED.value,
            ScopeDiffCategory.UNRESOLVED_CONFLICTS.value,
        } <= cats

        # Verify source passage references on diff items and estimate recalculation
        assert all(
            len(item["source_refs"]) >= 1
            for item in report["items"]
            if item["category"] != ScopeDiffCategory.UNRESOLVED_CONFLICTS.value
        )
        est_diff = report["estimate_diff"]
        assert est_diff["baseline_likely_hours"] != est_diff["revised_likely_hours"]
        assert est_diff["delta_likely_hours"] == round(
            est_diff["revised_likely_hours"] - est_diff["baseline_likely_hours"], 2
        )
        assert len(est_diff["affected_task_ids"]) >= 1

        # 6. Revised draft v2 CANNOT be released until explicitly approved!
        blocked_v2 = client.post(
            f"/versions/{v2_id}/release",
            json={"actor": "sales@company.com"},
        )
        assert blocked_v2.status_code == 403

        # 7. Approve v2 -> supersedes v1, unlocks release of v2
        app_v2 = client.post(
            f"/versions/{v2_id}/approve",
            json={
                "reviewer_id": "director@company.com",
                "review_notes": "Approved Meeting C revised scope and March 10 target.",
            },
        )
        assert app_v2.status_code == 200
        assert app_v2.json()["status"] == "approved"

        rel_v2 = client.post(
            f"/versions/{v2_id}/release",
            json={"actor": "director@company.com"},
        )
        assert rel_v2.status_code == 200
        assert rel_v2.json()["released_to_client"] is True
        assert rel_v2.json()["released_at"] is not None

        # Superseded v1 CANNOT be released now
        blocked_old = client.post(
            f"/versions/{v1_id}/release",
            json={"actor": "sales@company.com"},
        )
        assert blocked_old.status_code == 403

        # 8. Inspect append-only version & audit history
        hist = client.get("/projects/proj-greenvalley-web/versions").json()
        assert hist["active_approved_version_id"] == v2_id
        assert len(hist["versions"]) == 2
        assert hist["versions"][0]["status"] == "superseded"
        assert hist["versions"][0]["reviewed_by"] == "principal-sa@company.com"
        assert hist["versions"][0]["package"]["estimates"]["total_likely_hours"] == v1["estimate_summary"]["likely_hours"]
        assert hist["versions"][1]["status"] == "approved"
        assert hist["versions"][1]["released_to_client"] is True

        event_types = [e["event_type"] for e in hist["audit_events"]]
        assert "draft_created" in event_types
        assert "release_blocked_unapproved" in event_types
        assert "version_approved" in event_types
        assert "followup_diff_created" in event_types
        assert "version_released" in event_types


def test_potentially_out_of_scope_detection_and_unapproved_draft_isolation(
    task3_session_factory: sessionmaker[Session],
) -> None:
    async def run() -> None:
        mtg_a = load_transcript_file(TRANSCRIPTS_DIR / "meeting_a_website_improvements.txt")

        # Follow-up requesting core authentication rebuild (excluded in Meeting A) + native mobile app
        followup_oos = parse_transcript_text(
            """Meeting-ID: mtg-c-oos-003
Project-ID: proj-greenvalley-web
Parent-Meeting-ID: mtg-a-website-001
Title: Out-of-Scope Request Follow-up
Date: 2026-12-11
Participants: Maya Lin (Founder)

=== Section: New Requests ===
[00:02:00] Maya Lin (Founder): We also want to rebuild core authentication and launch a native iOS mobile app for members.
"""
        )

        # Unapproved intermediate draft that must NOT be used as the baseline
        unapproved_mid = parse_transcript_text(
            """Meeting-ID: mtg-a-unapproved-mid
Project-ID: proj-greenvalley-web
Parent-Meeting-ID: mtg-a-website-001
Title: Unapproved Mid Draft
Date: 2026-12-05
Participants: Maya Lin (Founder)

=== Section: Mid ===
[00:01:00] Maya Lin (Founder): We want a custom forum module added.
"""
        )

        def task1_ok(_r: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "query": "q",
                    "answer": "Insufficient evidence.",
                    "grounded": False,
                    "citations": [],
                    "image_references": [],
                    "insufficient_evidence": True,
                },
            )

        settings = MeetingScopeSettings(_env_file=None, TASK1_BASE_URL="http://task1.local")
        pipeline = TranscriptToScopePipeline.from_settings(
            settings,
            task1_transport=httpx.MockTransport(task1_ok),
            use_claude=False,
        )

        with task3_session_factory() as db:
            service = ScopeApprovalService(db=db, pipeline=pipeline)
            v1 = await service.create_initial_draft([mtg_a], created_by="consultant")
            service.approve_version(v1.version_id, reviewer_id="lead")

            # Create an unapproved v2 draft (and reject it or leave it as draft)
            v2_unapproved = await service.create_followup_diff_draft(
                project_id="proj-greenvalley-web",
                baseline_docs=[mtg_a],
                followup_docs=[unapproved_mid],
                created_by="consultant",
            )
            assert v2_unapproved.status == ScopeVersionStatus.DRAFT

            # Follow-up v3 MUST still compare against APPROVED v1, not unapproved v2!
            v3 = await service.create_followup_diff_draft(
                project_id="proj-greenvalley-web",
                baseline_docs=[mtg_a],
                followup_docs=[followup_oos],
                created_by="consultant",
            )
            assert v3.parent_version_id == v1.version_id
            assert v3.change_report is not None
            assert v3.change_report.baseline_version_id == v1.version_id
            assert any(
                item.category == ScopeDiffCategory.POTENTIALLY_OUT_OF_SCOPE
                for item in v3.change_report.items
            )

        await pipeline.aclose()

    asyncio.run(run())


def test_claude_scope_diff_analyzer_enriches_summary_with_schema_validation(
    task3_session_factory: sessionmaker[Session],
) -> None:
    async def run() -> None:
        mtg_a = load_transcript_file(TRANSCRIPTS_DIR / "meeting_a_website_improvements.txt")
        mtg_c = load_transcript_file(TRANSCRIPTS_DIR / "meeting_c_website_followup.txt")

        def task1_ok(_r: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "query": "q",
                    "answer": "Configurable in General Settings.",
                    "grounded": True,
                    "citations": [
                        {
                            "document_id": "1",
                            "title": "Settings Guide",
                            "source_url": "https://docs.example.com/1",
                            "excerpt": "Supported via settings.",
                            "relevance_score": 0.9,
                        }
                    ],
                    "image_references": [],
                    "insufficient_evidence": False,
                },
            )

        def claude_diff_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "summary": "Claude Summary: Added Saved Search Alerts, dropped hero video redesign, and shifted target date to 2027-03-10.",
                                    "additional_impact_notes": {
                                        "diff-01": "Verified impact note from Claude."
                                    },
                                }
                            ),
                        }
                    ]
                },
            )

        settings = MeetingScopeSettings(_env_file=None, TASK1_BASE_URL="http://task1.local")
        pipeline = TranscriptToScopePipeline.from_settings(
            settings,
            task1_transport=httpx.MockTransport(task1_ok),
            use_claude=False,
        )
        diff_mod = load_scope_diff_engine()
        claude_diff = diff_mod.ClaudeScopeDiffAnalyzer(
            ClaudeScopeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
                transport=httpx.MockTransport(claude_diff_handler),
            )
        )

        with task3_session_factory() as db:
            service = ScopeApprovalService(
                db=db,
                pipeline=pipeline,
                diff_analyzer=claude_diff,
            )
            v1 = await service.create_initial_draft([mtg_a], created_by="consultant")
            service.approve_version(v1.version_id, reviewer_id="lead")
            v2 = await service.create_followup_diff_draft(
                project_id="proj-greenvalley-web",
                baseline_docs=[mtg_a],
                followup_docs=[mtg_c],
                created_by="consultant",
            )
            assert v2.change_report is not None
            assert v2.change_report.model_used == "claude-sonnet-4-20250514"
            assert v2.change_report.summary.startswith("Claude Summary:")

        await pipeline.aclose()

    asyncio.run(run())
