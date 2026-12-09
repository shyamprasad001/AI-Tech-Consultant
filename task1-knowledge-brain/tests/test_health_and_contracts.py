"""Contract and health check tests for Task 1 Knowledge Brain."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.schemas import (
    EscalationFlag,
    EscalationPriority,
    ImageReference,
    QueryResponse,
    SourceCitation,
)


def test_health_endpoint_reports_ok_and_sqlite_dialect(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "task1-knowledge-brain"
    assert data["database"]["status"] == "ok"
    assert data["database"]["dialect"] == "sqlite"
    assert "timestamp" in data


def test_query_returns_explicit_insufficient_evidence_stub(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={
            "query": "Does the platform support SSO via SAML 2.0?",
            "conversation_id": "conv-123",
            "top_k": 5,
            "include_images": True,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "Does the platform support SSO via SAML 2.0?"
    assert data["grounded"] is False
    assert data["insufficient_evidence"] is True
    assert data["needs_human"] is True
    assert data["insufficiency_reason"] == "knowledge_index_empty"
    assert data["citations"] == []
    assert data["image_references"] == []
    assert data["confidence"] == 0.0
    assert data["escalation"]["recommended"] is True
    assert data["escalation"]["priority"] == "medium"


def test_query_rejects_empty_question(client: TestClient) -> None:
    response = client.post("/query", json={"query": ""})
    assert response.status_code == 422


def test_query_response_schema_supports_grounded_citations_and_images() -> None:
    payload = QueryResponse(
        query="How do I configure webhook retries?",
        answer="Webhook retries use exponential backoff up to 5 attempts.",
        grounded=True,
        confidence=0.92,
        citations=[
            SourceCitation(
                document_id="doc-webhooks-01",
                title="Webhooks Guide",
                source_url="https://docs.example.com/webhooks",
                section="Retry Policy",
                excerpt="Failed deliveries are retried up to 5 times.",
                relevance_score=0.94,
            )
        ],
        image_references=[
            ImageReference(
                image_id="img-retry-diagram",
                document_id="doc-webhooks-01",
                image_url="https://docs.example.com/assets/retry-flow.png",
                caption="Webhook retry backoff timeline",
                alt_text="Diagram showing retry intervals",
                page_or_section="Retry Policy",
            )
        ],
        insufficient_evidence=False,
        insufficiency_reason=None,
        escalation=EscalationFlag(recommended=False),
        model_used="claude-sonnet-4-20250514",
        generated_at=datetime.now(timezone.utc),
    )
    assert payload.grounded is True
    assert len(payload.citations) == 1
    assert len(payload.image_references) == 1
    assert payload.escalation.recommended is False


def test_ingestion_run_and_status_roundtrip(client: TestClient) -> None:
    initial_status = client.get("/ingestion/status")
    assert initial_status.status_code == 200
    assert initial_status.json()["total_runs"] == 0
    assert initial_status.json()["latest_run"] is None

    create_resp = client.post(
        "/ingestion/run",
        json={
            "seed_urls": ["https://docs.example.com/getting-started"],
            "source_label": "product-docs",
            "full_refresh": False,
            "max_pages": 25,
            "dry_run": True,
        },
    )
    assert create_resp.status_code == 202
    created = create_resp.json()
    assert created["status"] == "queued"
    assert created["source_label"] == "product-docs"
    assert created["seed_urls"] == ["https://docs.example.com/getting-started"]
    run_id = created["run_id"]

    status_resp = client.get("/ingestion/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["total_runs"] == 1
    assert status_data["latest_run"]["run_id"] == run_id
    assert status_data["latest_run"]["status"] == "queued"

    by_id_resp = client.get(f"/ingestion/status?run_id={run_id}")
    assert by_id_resp.status_code == 200
    assert by_id_resp.json()["latest_run"]["run_id"] == run_id

    missing_resp = client.get("/ingestion/status?run_id=does-not-exist")
    assert missing_resp.status_code == 404


def test_escalation_create_and_resolve_roundtrip(client: TestClient) -> None:
    create_resp = client.post(
        "/escalations",
        json={
            "query": "What is our HIPAA BAA SLA for enterprise tier?",
            "reason": "insufficient_evidence",
            "priority": EscalationPriority.HIGH.value,
            "conversation_id": "conv-999",
            "requester_email": "lead@example.com",
            "context_summary": "Prospect asked during technical discovery.",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    escalation_id = created["escalation_id"]
    assert created["status"] == "open"
    assert created["priority"] == "high"
    assert created["resolved_at"] is None

    resolve_resp = client.post(
        f"/escalations/{escalation_id}/resolve",
        json={
            "resolved_by": "solutions-architect@example.com",
            "resolution_notes": "Confirmed enterprise BAA terms in legal handbook v2.3.",
            "verified_sources": ["https://internal.example.com/legal/baa"],
        },
    )
    assert resolve_resp.status_code == 200
    resolved = resolve_resp.json()
    assert resolved["status"] == "resolved"
    assert resolved["resolved_by"] == "solutions-architect@example.com"
    assert resolved["verified_sources"] == ["https://internal.example.com/legal/baa"]
    assert resolved["resolved_at"] is not None

    duplicate_resolve = client.post(
        f"/escalations/{escalation_id}/resolve",
        json={
            "resolved_by": "solutions-architect@example.com",
            "resolution_notes": "Duplicate attempt",
        },
    )
    assert duplicate_resolve.status_code == 409

    missing_resolve = client.post(
        "/escalations/non-existent-id/resolve",
        json={
            "resolved_by": "solutions-architect@example.com",
            "resolution_notes": "Missing ticket",
        },
    )
    assert missing_resolve.status_code == 404
