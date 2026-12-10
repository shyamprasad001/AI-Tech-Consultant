"""Tests for auto-escalation, versioned knowledge updates, scope/expiration guards, and eval appending."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.database import get_db
from app.main import create_app, get_rag_service, get_retriever
from app.models import EscalationRecord, EvaluationCaseRecord, VersionedKnowledgeRecord
from retrieval.embeddings import LocalHashingEmbeddingProvider
from retrieval.rag import ClaudeAnswerClient, GroundedRAGService
from retrieval.vector_store import ChromaVectorBackend, HybridRetriever, RetrievalConfig


def _build_client(
    db_session_factory: sessionmaker[Session],
    backend: ChromaVectorBackend,
    eval_path: Path,
    claude_transport: httpx.BaseTransport,
) -> TestClient:
    app = create_app()
    embedder = LocalHashingEmbeddingProvider(dimension=384)
    retrieval_cfg = RetrievalConfig(search_mode="hybrid", min_relevance_score=0.2)
    retriever = HybridRetriever(backend=backend, embedder=embedder, config=retrieval_cfg)
    claude_client = ClaudeAnswerClient(
        api_key="test-anthropic-key",
        model_name="claude-sonnet-4-20250514",
        transport=claude_transport,
    )

    def _override_db():
        with db_session_factory() as s:
            yield s

    def _override_rag():
        with db_session_factory() as s:
            yield GroundedRAGService(
                retriever=retriever,
                generator=claude_client,
                retrieval_config=retrieval_cfg,
                db=s,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_rag_service] = _override_rag
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        ANTHROPIC_API_KEY="test-anthropic-key",
        EMBEDDING_PROVIDER="local-hashing",
        EVAL_CASES_PATH=str(eval_path),
    )
    return TestClient(app)


def test_query_abstention_auto_escalates_and_resolution_feeds_retrieval_and_eval_set(
    db_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    backend = ChromaVectorBackend(persist_path=tmp_path / "chroma_esc")
    eval_path = tmp_path / "eval_cases.jsonl"

    def claude_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][0]["content"]
        # Extract the first chunk id present in <retrieved_evidence>
        import re

        match = re.search(r'<chunk id="([^"]+)"', user_msg)
        cid = match.group(1) if match else ""
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "answer": "Enterprise SSO supports SAML 2.0 via Okta and Azure AD.",
                                "sufficient_evidence": True,
                                "insufficiency_reason": None,
                                "cited_chunk_ids": [cid],
                                "confidence": 0.94,
                            }
                        ),
                    }
                ]
            },
        )

    with _build_client(
        db_session_factory, backend, eval_path, httpx.MockTransport(claude_handler)
    ) as client:
        # 1. Query on empty index -> auto-creates open escalation ticket
        q1 = client.post(
            "/query",
            json={
                "query": "Does Enterprise support SAML 2.0 SSO with Okta?",
                "conversation_id": "conv-sso-1",
            },
        )
        assert q1.status_code == 200
        q1_data = q1.json()
        assert q1_data["insufficient_evidence"] is True
        assert q1_data["needs_human"] is True
        esc_id = q1_data["escalation"]["escalation_id"]
        assert esc_id is not None

        # List & inspect open escalation
        list_resp = client.get("/escalations?status=open")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["items"][0]["escalation_id"] == esc_id

        # 2. Human expert resolves escalation -> publishes versioned knowledge + appends eval case
        res_resp = client.post(
            f"/escalations/{esc_id}/resolve",
            json={
                "resolved_by": "principal-sa@example.com",
                "resolution_notes": "Confirmed SAML 2.0 SSO support for Okta & Azure AD on Enterprise.",
                "approved_answer": "Enterprise plans support SAML 2.0 SSO with Okta and Azure AD.",
                "verified_sources": ["https://internal.example.com/security/saml-sso"],
                "knowledge_scope": "global",
                "review_after_days": 90,
                "publish_to_knowledge_base": True,
            },
        )
        assert res_resp.status_code == 200
        res_data = res_resp.json()
        assert res_data["status"] == "resolved"
        assert res_data["knowledge_record_id"] is not None
        assert res_data["eval_case_id"] is not None

        # Verify evaluation case appended to both SQLite and JSONL file
        assert eval_path.exists()
        lines = eval_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["query"] == "Does Enterprise support SAML 2.0 SSO with Okta?"

        # 3. Subsequent identical query now succeeds with grounded citation from verified knowledge
        q2 = client.post(
            "/query",
            json={"query": "Does Enterprise support SAML 2.0 SSO with Okta?"},
        )
        assert q2.status_code == 200
        q2_data = q2.json()
        assert q2_data["grounded"] is True
        assert q2_data["insufficient_evidence"] is False
        assert q2_data["needs_human"] is False
        assert len(q2_data["citations"]) == 1
        assert q2_data["citations"][0]["source_url"] == "https://internal.example.com/security/saml-sso"

    with db_session_factory() as db:
        vk_rows = list(db.scalars(select(VersionedKnowledgeRecord)))
        assert len(vk_rows) == 1
        assert vk_rows[0].version == 1
        assert vk_rows[0].status == "active"
        assert vk_rows[0].review_due_at is not None
        assert len(list(db.scalars(select(EvaluationCaseRecord)))) == 1
        assert db.get(EscalationRecord, esc_id).status == "resolved"


def test_account_scoped_and_expired_knowledge_do_not_leak_globally(
    db_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    backend = ChromaVectorBackend(persist_path=tmp_path / "chroma_scope")
    eval_path = tmp_path / "eval_scope.jsonl"

    def claude_handler(request: httpx.Request) -> httpx.Response:
        import re

        body = json.loads(request.content.decode("utf-8"))
        match = re.search(r'<chunk id="([^"]+)"', body["messages"][0]["content"])
        cid = match.group(1) if match else ""
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "answer": "Account acct-vip has a custom 500k daily webhook limit.",
                                "sufficient_evidence": True,
                                "insufficiency_reason": None,
                                "cited_chunk_ids": [cid],
                                "confidence": 0.9,
                            }
                        ),
                    }
                ]
            },
        )

    with _build_client(
        db_session_factory, backend, eval_path, httpx.MockTransport(claude_handler)
    ) as client:
        # Account-specific escalation missing account_id -> 422
        esc_acct = client.post(
            "/escalations",
            json={
                "query": "What is our custom daily webhook rate limit?",
                "reason": "customer_specific_quota",
            },
        ).json()["escalation_id"]

        bad_res = client.post(
            f"/escalations/{esc_acct}/resolve",
            json={
                "resolved_by": "sa@example.com",
                "resolution_notes": "Custom 500k daily limit for VIP.",
                "knowledge_scope": "account_specific",
            },
        )
        assert bad_res.status_code == 422

        # Resolve properly with applicable_account_id="acct-vip"
        ok_res = client.post(
            f"/escalations/{esc_acct}/resolve",
            json={
                "resolved_by": "sa@example.com",
                "resolution_notes": "Custom 500k daily limit for acct-vip.",
                "knowledge_scope": "account_specific",
                "applicable_account_id": "acct-vip",
            },
        )
        assert ok_res.status_code == 200

        # Global query without account_id MUST NOT retrieve acct-vip's private override
        q_global = client.post(
            "/query",
            json={"query": "What is our custom daily webhook rate limit?"},
        )
        assert q_global.json()["insufficient_evidence"] is True

        # Query for a different account MUST NOT retrieve acct-vip's override
        q_other = client.post(
            "/query",
            json={
                "query": "What is our custom daily webhook rate limit?",
                "metadata_filters": {"account_id": "acct-other"},
            },
        )
        assert q_other.json()["insufficient_evidence"] is True

        # Query for acct-vip DOES retrieve the scoped override
        q_vip = client.post(
            "/query",
            json={
                "query": "What is our custom daily webhook rate limit?",
                "metadata_filters": {"account_id": "acct-vip"},
            },
        )
        assert q_vip.json()["grounded"] is True

        # Temporary knowledge with past expires_at is automatically excluded
        esc_tmp = client.post(
            "/escalations",
            json={
                "query": "Is maintenance window active tonight?",
                "reason": "temporary_notice",
            },
        ).json()["escalation_id"]
        past_expiry = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        client.post(
            f"/escalations/{esc_tmp}/resolve",
            json={
                "resolved_by": "ops@example.com",
                "resolution_notes": "Maintenance tonight 01:00 UTC.",
                "knowledge_scope": "temporary",
                "expires_at": past_expiry,
            },
        )
        q_expired = client.post(
            "/query",
            json={"query": "Is maintenance window active tonight?"},
        )
        assert q_expired.json()["insufficient_evidence"] is True
