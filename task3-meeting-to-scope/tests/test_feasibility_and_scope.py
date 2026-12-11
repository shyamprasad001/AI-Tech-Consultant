"""Tests for Task 1 HTTP feasibility checks, verifiable SOW, three-point estimates, and proposal consistency."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from agents.feasibility import AsyncTask1FeasibilityClient, FeasibilityChecker, DeterministicFeasibilityClassifier
from agents.pipeline import TranscriptToScopePipeline
from agents.scope_builder import is_verifiable_criterion, make_verifiable_criteria
from app.config import MeetingScopeSettings
from app.schemas import (
    EstimatedTask,
    FeasibilityCategory,
    PricingConfig,
    TaskCategory,
)
from transcripts.loader import TRANSCRIPTS_DIR, load_transcript_file


def test_task3_does_not_import_task1_internals() -> None:
    root = Path(__file__).resolve().parents[1]
    for folder in ("app", "agents", "transcripts"):
        for py_file in (root / folder).glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "task1-knowledge-brain" not in content
            assert "from retrieval." not in content
            assert "from ingestion." not in content
            assert "from multimodal." not in content


def test_verifiable_acceptance_criteria_and_task_range_validation() -> None:
    assert is_verifiable_criterion("Improve search") is False
    assert is_verifiable_criterion("Better mobile") is False
    assert is_verifiable_criterion(
        "Verify location autocomplete returns matching city suggestions within 500ms on desktop and mobile."
    ) is True

    upgraded = make_verifiable_criteria(
        ["Improve search"],
        deliverable_title="Search Autocomplete",
        requirement_desc="Add city/zip autocomplete to directory search",
        feasibility=FeasibilityCategory.EXISTING_FEATURE_WITH_LIMITATION,
    )
    assert all(is_verifiable_criterion(c) for c in upgraded)

    # EstimatedTask enforces low_hours <= likely_hours <= high_hours
    with pytest.raises(ValidationError):
        EstimatedTask(
            task_id="bad-1",
            deliverable_id="DEL-01",
            title="Invalid task",
            category=TaskCategory.BACKEND,
            low_hours=10.0,
            likely_hours=5.0,
            high_hours=12.0,
            reasoning="Invalid",
            comparable_context="None",
        )


def test_all_four_feasibility_categories_and_task1_timeout_handling() -> None:
    async def run() -> None:
        mtg_a = load_transcript_file(TRANSCRIPTS_DIR / "meeting_a_website_improvements.txt")
        mtg_c = load_transcript_file(TRANSCRIPTS_DIR / "meeting_c_website_followup.txt")

        def task1_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/query":
                q = json.loads(request.content.decode("utf-8"))["query"].lower()
                # 1. existing_configuration
                if "open graph" in q or "social" in q:
                    return httpx.Response(
                        200,
                        json={
                            "query": q,
                            "answer": "Upload your Open Graph sharing image directly in General Settings > Social Media Tab.",
                            "grounded": True,
                            "citations": [
                                {
                                    "document_id": "12000000520",
                                    "title": "Social Media Sharing Image",
                                    "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000520",
                                    "section": "Social Media Tab",
                                    "excerpt": "Configure social sharing image in General Settings.",
                                    "relevance_score": 0.93,
                                }
                            ],
                            "image_references": [],
                            "insufficient_evidence": False,
                        },
                    )
                # 2. existing_feature_with_limitation
                if "location" in q or "logo" in q or "scaling" in q or "search" in q:
                    return httpx.Response(
                        200,
                        json={
                            "query": q,
                            "answer": "Location autocomplete is supported with the Multi-Location Add-on; however, multi-category AND filtering has a documented limitation.",
                            "grounded": True,
                            "citations": [
                                {
                                    "document_id": "12000000821",
                                    "title": "Multi Location Add-on",
                                    "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000821",
                                    "section": "Location Search",
                                    "excerpt": "Requires Multi-Location Add-on; multi-category combination is limited.",
                                    "relevance_score": 0.87,
                                }
                            ],
                            "image_references": [],
                            "insufficient_evidence": False,
                        },
                    )
                # 3. potential_custom_development
                if "saved search" in q or "sticky" in q:
                    return httpx.Response(
                        200,
                        json={
                            "query": q,
                            "answer": "This workflow is not natively supported and requires custom development via webhook/API.",
                            "grounded": True,
                            "citations": [
                                {
                                    "document_id": "9001",
                                    "title": "Custom Extensions Guide",
                                    "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/9001",
                                    "section": "Custom API",
                                    "excerpt": "Custom development required for scheduled saved-search digests.",
                                    "relevance_score": 0.82,
                                }
                            ],
                            "image_references": [],
                            "insufficient_evidence": False,
                        },
                    )
                # 4. needs_clarification (missing retrieval hit)
                return httpx.Response(
                    200,
                    json={
                        "query": q,
                        "answer": "Insufficient evidence in Knowledge Brain.",
                        "grounded": False,
                        "citations": [],
                        "image_references": [],
                        "insufficient_evidence": True,
                        "insufficiency_reason": "no_relevant_evidence",
                    },
                )
            return httpx.Response(404)

        settings = MeetingScopeSettings(
            _env_file=None,
            TASK1_BASE_URL="http://task1.local",
            PROPOSAL_HOURLY_RATE=175.0,
            PROPOSAL_CURRENCY="USD",
            PROPOSAL_TAX_RATE_PERCENT=10.0,
        )
        pipeline = TranscriptToScopePipeline.from_settings(
            settings,
            task1_transport=httpx.MockTransport(task1_handler),
            use_claude=False,
        )
        pkg = await pipeline.build_full_package([mtg_a, mtg_c])
        await pipeline.aclose()

        categories_found = set(pkg.feasibility_report.counts_by_category.keys())
        assert {
            FeasibilityCategory.EXISTING_CONFIGURATION.value,
            FeasibilityCategory.EXISTING_FEATURE_WITH_LIMITATION.value,
            FeasibilityCategory.POTENTIAL_CUSTOM_DEVELOPMENT.value,
            FeasibilityCategory.NEEDS_CLARIFICATION.value,
        } <= categories_found

        # Every needs_clarification item must flag requires_expert_verification=True
        clarif_items = [
            i
            for i in pkg.feasibility_report.items
            if i.classification == FeasibilityCategory.NEEDS_CLARIFICATION
        ]
        assert clarif_items
        assert all(i.requires_expert_verification is True for i in clarif_items)

        # Grounded feasibility items preserve citations
        grounded_items = [i for i in pkg.feasibility_report.items if i.task1_grounded]
        assert grounded_items
        assert all(len(i.citations) >= 1 for i in grounded_items)

        # Scope of Work checks
        sow = pkg.scope_of_work
        assert sow.project_objective and sow.current_problem and sow.proposed_solution
        assert sow.deliverables
        assert any("hero" in ex.lower() for ex in sow.exclusions)
        for d in sow.deliverables:
            assert all(is_verifiable_criterion(c) for c in d.acceptance_criteria)

        # Granular Estimates checks (all 6 TaskCategory buckets present + valid ranges)
        est = pkg.estimates
        assert est.tasks
        assert {t.category for t in est.tasks} == set(TaskCategory)
        assert est.total_low_hours == pytest.approx(sum(t.low_hours for t in est.tasks))
        assert est.total_likely_hours == pytest.approx(sum(t.likely_hours for t in est.tasks))
        assert est.total_high_hours == pytest.approx(sum(t.high_hours for t in est.tasks))
        assert est.total_low_hours <= est.total_likely_hours <= est.total_high_hours

        # Proposal consistency with SOW and Estimates
        prop = pkg.proposal
        assert prop.effort_and_pricing.hourly_rate == 175.0
        assert prop.effort_and_pricing.tax_rate_percent == 10.0
        assert prop.effort_and_pricing.is_provisional_estimate is True
        assert prop.effort_and_pricing.likely_subtotal == pytest.approx(
            round(est.total_likely_hours * 175.0, 2)
        )
        assert prop.effort_and_pricing.likely_total == pytest.approx(
            round(est.total_likely_hours * 175.0 * 1.10, 2)
        )
        assert [d.deliverable_id for d in prop.scope_and_deliverables] == [
            d.deliverable_id for d in sow.deliverables
        ]
        assert prop.risks_and_open_questions == sow.open_questions_and_risks

        # Task 1 timeout fallback: must classify all items as needs_clarification without crashing
        def timeout_handler(_r: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Task 1 timed out")

        down_client = AsyncTask1FeasibilityClient(
            base_url="http://task1.local",
            max_retries=0,
            transport=httpx.MockTransport(timeout_handler),
        )
        checker = FeasibilityChecker(
            task1_client=down_client,
            classifier=DeterministicFeasibilityClassifier(),
        )
        down_report = await checker.check_project(pkg.project_view)
        await down_client.aclose()
        assert down_report.task1_reachable is False
        assert all(
            item.classification == FeasibilityCategory.NEEDS_CLARIFICATION
            and item.requires_expert_verification is True
            and item.task1_available is False
            for item in down_report.items
        )

    asyncio.run(run())


def test_claude_end_to_end_feasibility_sow_estimate_and_proposal_mocked() -> None:
    async def run() -> None:
        raw = """Meeting-ID: mtg-mini-001
Project-ID: proj-mini
Date: 2026-12-11
Participants: Founder, Consultant

=== Section: Checkout ===
[00:00:10] Founder (Founder): We must add a custom single-page checkout with ShipFlow webhook notifications.
"""
        from transcripts.loader import parse_transcript_text

        doc = parse_transcript_text(raw)

        def task1_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(
                200,
                json={
                    "query": "checkout shipflow",
                    "answer": "Custom API webhooks are required for third-party ShipFlow integration.",
                    "grounded": True,
                    "citations": [
                        {
                            "document_id": "8801",
                            "title": "Webhooks Guide",
                            "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/8801",
                            "section": "Custom API",
                            "excerpt": "Outbound webhooks require custom event payload mapping.",
                            "relevance_score": 0.9,
                        }
                    ],
                    "image_references": [],
                    "insufficient_evidence": False,
                },
            )

        def claude_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sys_prompt = body["system"]

            if "extracting structured scope records" in sys_prompt:
                out = {
                    "chunk_id": "mtg-mini-001::chunk::0",
                    "requirements": [
                        {
                            "requirement_id": "req-mini-1",
                            "description": "Build single-page checkout with ShipFlow webhook notifications",
                            "source_ref": {
                                "meeting_id": "mtg-mini-001",
                                "meeting_date": "2026-12-11",
                                "chunk_id": "mtg-mini-001::chunk::0",
                                "speaker": "Founder",
                                "timestamp_start": "00:00:10",
                                "timestamp_end": "00:00:10",
                                "turn_start": 0,
                                "turn_end": 0,
                                "quote": "We must add a custom single-page checkout with ShipFlow webhook notifications.",
                            },
                            "status": "confirmed",
                            "priority": "must_have",
                            "is_inferred": False,
                            "dependencies": ["ShipFlow"],
                        }
                    ],
                }
            elif "classifying product feasibility" in sys_prompt:
                out = {
                    "classification": "potential_custom_development",
                    "rationale": "Webhooks Guide confirms ShipFlow payload mapping requires custom development.",
                    "limitations_noted": ["Requires ShipFlow production API credentials."],
                    "requires_expert_verification": False,
                    "verification_note": None,
                }
            elif "writing a structured Scope of Work" in sys_prompt:
                out = {
                    "project_title": "Mini Checkout & ShipFlow Integration SOW",
                    "project_objective": "Deliver single-page checkout and reliable ShipFlow order webhook dispatch.",
                    "current_problem": "Current multi-step checkout lacks real-time ShipFlow fulfillment hooks.",
                    "proposed_solution": "Implement single-page checkout UI and signed ShipFlow webhook dispatcher with retries.",
                    "deliverables": [
                        {
                            "deliverable_id": "DEL-01",
                            "title": "Single-Page Checkout & ShipFlow Webhook",
                            "description": "Custom single-page checkout posting signed events to ShipFlow.",
                            "linked_requirement_ids": ["req-mini-1"],
                            "feasibility_category": "potential_custom_development",
                            "acceptance_criteria": [
                                "Verify paid orders trigger an HTTP POST JSON webhook to ShipFlow and retry up to 3 times on HTTP 5xx."
                            ],
                            "dependencies": ["ShipFlow"],
                        }
                    ],
                    "exclusions": ["Custom ERP warehouse UI changes"],
                    "assumptions_and_dependencies": ["ShipFlow sandbox credentials provided by client."],
                    "client_responsibilities": ["Supply ShipFlow HMAC secret."],
                    "open_questions_and_risks": ["Confirm ShipFlow rate limits before load testing."],
                }
            elif "granular three-point engineering hour estimates" in sys_prompt:
                out = {
                    "tasks": [
                        {
                            "task_id": "DEL-01-req",
                            "deliverable_id": "DEL-01",
                            "title": "Specs & ShipFlow payload mapping",
                            "category": "requirements_design",
                            "low_hours": 2.0,
                            "likely_hours": 4.0,
                            "high_hours": 6.0,
                            "reasoning": "Payload contract review",
                            "comparable_context": "Standard REST webhook spec",
                            "assumptions": ["Docs available"],
                            "dependencies": ["ShipFlow"],
                            "confidence_level": "medium",
                        },
                        {
                            "task_id": "DEL-01-be",
                            "deliverable_id": "DEL-01",
                            "title": "Checkout API & webhook retry worker",
                            "category": "backend",
                            "low_hours": 8.0,
                            "likely_hours": 12.0,
                            "high_hours": 18.0,
                            "reasoning": "Checkout state + retry queue",
                            "comparable_context": "Stripe/ERP webhook worker",
                            "assumptions": ["Staging sandbox ready"],
                            "dependencies": ["ShipFlow"],
                            "confidence_level": "medium",
                            "uncertainty_notes": "Contingency for ShipFlow rate limit behavior.",
                        },
                    ],
                    "uncertainty_summary": "Provisional range pending ShipFlow sandbox docs.",
                }
            else:
                out = {
                    "proposal_title": "Client Proposal — Mini Checkout & ShipFlow",
                    "executive_summary": "Provisional proposal covering DEL-01 across 10–24 hours (16h likely).",
                    "problem_and_solution": "Streamlines checkout and automates ShipFlow fulfillment dispatch.",
                    "approval_and_next_steps": "Pending human consultant review and ShipFlow credential delivery.",
                }

            return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(out)}]})

        settings = MeetingScopeSettings(
            _env_file=None,
            ANTHROPIC_API_KEY="test-key",
            ANTHROPIC_MODEL="claude-sonnet-4-20250514",
            TASK1_BASE_URL="http://task1.local",
        )
        pipeline = TranscriptToScopePipeline.from_settings(
            settings,
            anthropic_transport=httpx.MockTransport(claude_handler),
            task1_transport=httpx.MockTransport(task1_handler),
            use_claude=True,
        )
        pkg = await pipeline.build_full_package(
            [doc],
            pricing_config=PricingConfig(hourly_rate=200.0, currency="EUR", tax_rate_percent=20.0),
        )
        await pipeline.aclose()

        assert pkg.feasibility_report.model_used == "claude-sonnet-4-20250514"
        assert pkg.estimates.total_low_hours == 10.0
        assert pkg.estimates.total_likely_hours == 16.0
        assert pkg.estimates.total_high_hours == 24.0
        assert pkg.proposal.effort_and_pricing.currency == "EUR"
        assert pkg.proposal.effort_and_pricing.likely_subtotal == 3200.0
        assert pkg.proposal.effort_and_pricing.likely_tax == 640.0
        assert pkg.proposal.effort_and_pricing.likely_total == 3840.0
        assert pkg.proposal.scope_and_deliverables[0].likely_hours == 16.0

    asyncio.run(run())
