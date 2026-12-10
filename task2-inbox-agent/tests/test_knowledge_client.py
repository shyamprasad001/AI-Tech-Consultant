"""Tests for AsyncKnowledgeBrainClient HTTP behavior, error isolation, and decoupled imports."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from inbox_agent.knowledge_client import AsyncKnowledgeBrainClient


def test_task2_does_not_import_task1_internals() -> None:
    package_dir = Path(__file__).resolve().parents[1] / "inbox_agent"
    for py_file in package_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "task1-knowledge-brain" not in content
        assert "from app." not in content
        assert "from retrieval." not in content
        assert "from ingestion." not in content


def test_knowledge_client_grounded_and_abstention_responses() -> None:
    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/query":
                body = request.read().decode("utf-8")
                if "SAML" in body:
                    return httpx.Response(
                        200,
                        json={
                            "query": "SAML?",
                            "answer": "Insufficient evidence.",
                            "grounded": False,
                            "confidence": 0.0,
                            "citations": [],
                            "image_references": [],
                            "insufficient_evidence": True,
                            "insufficiency_reason": "no_relevant_evidence",
                            "needs_human": True,
                            "escalation": {"recommended": True, "escalation_id": "esc-1"},
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "query": "Where to upload social image?",
                        "answer": "Go to General Settings > Social Media Tab.",
                        "grounded": True,
                        "confidence": 0.91,
                        "citations": [
                            {
                                "document_id": "12000000520",
                                "title": "Social Media Sharing Image",
                                "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000520",
                                "section": "Social Media Tab",
                                "excerpt": "Upload your site share image under General Settings.",
                                "relevance_score": 0.88,
                            }
                        ],
                        "image_references": [],
                        "insufficient_evidence": False,
                        "insufficiency_reason": None,
                        "needs_human": False,
                        "escalation": {"recommended": False},
                    },
                )
            return httpx.Response(404)

        async with AsyncKnowledgeBrainClient(
            base_url="http://task1.local",
            transport=httpx.MockTransport(handler),
        ) as client:
            assert await client.check_health() is True

            ok = await client.query("Where to upload social image?")
            assert ok.available is True
            assert ok.grounded is True
            assert ok.insufficient_evidence is False
            assert len(ok.citations) == 1
            assert ok.citations[0].document_id == "12000000520"

            abstain = await client.query("Does Enterprise support SAML?")
            assert abstain.available is True
            assert abstain.grounded is False
            assert abstain.insufficient_evidence is True
            assert abstain.escalation is not None
            assert abstain.escalation.escalation_id == "esc-1"

    asyncio.run(run())


def test_knowledge_client_handles_timeouts_http_errors_and_invalid_json() -> None:
    async def run() -> None:
        # 1. Timeout
        def timeout_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("request timed out")

        async with AsyncKnowledgeBrainClient(
            base_url="http://task1.local",
            max_retries=1,
            transport=httpx.MockTransport(timeout_handler),
        ) as client:
            res = await client.query("How do webhooks work?")
            assert res.available is False
            assert res.grounded is False
            assert res.insufficient_evidence is True
            assert res.needs_human is True
            assert "timeout" in (res.error_detail or "").lower()

        # 2. HTTP 503 upstream failure
        async with AsyncKnowledgeBrainClient(
            base_url="http://task1.local",
            max_retries=0,
            transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down")),
        ) as client:
            assert await client.check_health() is False
            res = await client.query("How do webhooks work?")
            assert res.available is False
            assert "503" in (res.error_detail or "")

        # 3. Malformed JSON response
        async with AsyncKnowledgeBrainClient(
            base_url="http://task1.local",
            max_retries=0,
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not-json")),
        ) as client:
            res = await client.query("How do webhooks work?")
            assert res.available is False
            assert "invalid json" in (res.error_detail or "").lower()

    asyncio.run(run())
