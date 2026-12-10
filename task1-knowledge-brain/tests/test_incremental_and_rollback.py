"""Tests for daily incremental ingestion, removal deactivation, failure isolation, and rollback."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.database import get_db
from app.main import create_app, get_ingestion_pipeline, get_retriever
from app.models import ManifestEntryRecord, NormalizedArticleRecord
from ingestion.crawler import CrawlerConfig
from ingestion.incremental import IncrementalIngestionPipeline, rollback_ingestion_run
from retrieval.embeddings import LocalHashingEmbeddingProvider
from retrieval.vector_store import ChromaVectorBackend, HybridRetriever, RetrievalConfig


def _sitemap(entries: list[tuple[str, str]]) -> str:
    body = "\n".join(
        f"  <url><loc>{url}</loc><lastmod>{lastmod}</lastmod></url>"
        for url, lastmod in entries
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{body}\n"
        "</urlset>"
    )


async def _noop_sleep(_sec: float) -> None:
    return None


def test_incremental_updates_removal_deactivation_failure_isolation_and_rollback(
    db_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    base = "https://support.example.com"
    sitemap_url = f"{base}/support/sitemap.xml"
    url_1 = f"{base}/support/solutions/articles/1001-billing"
    url_2 = f"{base}/support/solutions/articles/1002-domains"
    url_3 = f"{base}/support/solutions/articles/1003-webhooks"
    url_4_bad = f"{base}/support/solutions/articles/1004-broken"

    # --- Phase 1: Initial ingestion of 2 articles (url_1, url_2) ---
    sitemap_v1 = _sitemap([
        (url_1, "2026-12-01T00:00:00Z"),
        (url_2, "2026-12-01T00:00:00Z"),
    ])
    pages_v1 = {
        url_1: "<html><body><article id='article-body'><h1>Billing</h1><p>Original billing rules v1.</p></article></body></html>",
        url_2: "<html><body><article id='article-body'><h1>Domains</h1><p>Configure CNAME records for custom domains.</p></article></body></html>",
    }

    def sync_v1(request: httpx.Request) -> httpx.Response:
        if str(request.url) == sitemap_url:
            return httpx.Response(200, text=sitemap_v1)
        return httpx.Response(404)

    async def async_v1(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == f"{base}/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if u in pages_v1:
            return httpx.Response(200, text=pages_v1[u])
        return httpx.Response(404)

    chroma_backend = ChromaVectorBackend(persist_path=tmp_path / "chroma_inc")
    embedder = LocalHashingEmbeddingProvider(dimension=384)
    retriever = HybridRetriever(
        backend=chroma_backend,
        embedder=embedder,
        config=RetrievalConfig(min_relevance_score=0.05),
    )

    with db_session_factory() as db:
        pipeline1 = IncrementalIngestionPipeline(
            db=db,
            retriever=retriever,
            crawler_config=CrawlerConfig(max_pages=10, rate_limit_seconds=0.0, max_retries=1),
            sleep_fn=_noop_sleep,
            sync_transport=httpx.MockTransport(sync_v1),
            async_transport=httpx.MockTransport(async_v1),
        )
        run1, summary1 = pipeline1.run(sitemap_url=sitemap_url, source_label="inc-test")
        assert summary1.version_number == 1
        assert summary1.added == 2
        assert summary1.updated == 0
        assert summary1.removed == 0
        assert retriever.count() == 2

    # --- Phase 2: Incremental run ---
    # - url_1 unchanged (must NOT be re-fetched)
    # - url_2 removed from sitemap (must be deactivated and excluded from retrieval)
    # - url_3 added
    # - url_4_bad fails with 404 (isolated; does not abort url_3)
    sitemap_v2 = _sitemap([
        (url_1, "2026-12-01T00:00:00Z"),
        (url_3, "2026-12-05T00:00:00Z"),
        (url_4_bad, "2026-12-05T00:00:00Z"),
    ])
    pages_v2 = {
        url_3: "<html><body><article id='article-body'><h1>Webhooks</h1><p>Webhook retry policy details.</p></article></body></html>",
    }
    fetched_in_v2: list[str] = []

    def sync_v2(request: httpx.Request) -> httpx.Response:
        if str(request.url) == sitemap_url:
            return httpx.Response(200, text=sitemap_v2)
        return httpx.Response(404)

    async def async_v2(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == f"{base}/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        fetched_in_v2.append(u)
        if u in pages_v2:
            return httpx.Response(200, text=pages_v2[u])
        return httpx.Response(404)

    with db_session_factory() as db:
        pipeline2 = IncrementalIngestionPipeline(
            db=db,
            retriever=retriever,
            crawler_config=CrawlerConfig(max_pages=10, rate_limit_seconds=0.0, max_retries=1),
            sleep_fn=_noop_sleep,
            sync_transport=httpx.MockTransport(sync_v2),
            async_transport=httpx.MockTransport(async_v2),
        )
        run2, summary2 = pipeline2.run(sitemap_url=sitemap_url, source_label="inc-test")
        assert summary2.version_number == 2
        assert summary2.added == 1
        assert summary2.unchanged == 1
        assert summary2.removed == 1
        assert summary2.deactivated == 1
        assert summary2.failed == 1
        assert url_1 not in fetched_in_v2

        # Removed article 1002 is deactivated and unreachable via retrieval
        art_1002 = db.get(NormalizedArticleRecord, "1002")
        assert art_1002 is not None and art_1002.active is False
        domain_hits = retriever.retrieve("Configure CNAME records for custom domains")
        assert all(h.article_id != "1002" for h in domain_hits)

        # Newly added article 1003 is searchable
        webhook_hits = retriever.retrieve("Webhook retry policy")
        assert any(h.article_id == "1003" for h in webhook_hits)

    # --- Phase 3: Rollback Run 2 via API endpoint ---
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session_factory()
    # Provide clean generator override for get_db
    def _override_db():
        with db_session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, EMBEDDING_PROVIDER="local-hashing"
    )

    with TestClient(app) as client:
        rb_resp = client.post(f"/ingestion/{run2.id}/rollback")
        assert rb_resp.status_code == 200
        rb_data = rb_resp.json()
        assert rb_data["status"] == "rolled_back"
        assert rb_data["restored_articles"] == 1
        assert rb_data["removed_added_articles"] == 1

        # Second rollback returns 409 Conflict
        dup_resp = client.post(f"/ingestion/{run2.id}/rollback")
        assert dup_resp.status_code == 409

        # Missing run returns 404
        missing_resp = client.post("/ingestion/nonexistent-run/rollback")
        assert missing_resp.status_code == 404

    # Verify post-rollback state: 1003 purged, 1002 restored and searchable again!
    with db_session_factory() as db:
        assert db.get(NormalizedArticleRecord, "1003") is None
        art_1002 = db.get(NormalizedArticleRecord, "1002")
        assert art_1002 is not None and art_1002.active is True
        manifest_1002 = db.get(ManifestEntryRecord, url_2)
        assert manifest_1002 is not None and manifest_1002.state != "removed"

    assert all(h.article_id != "1003" for h in retriever.retrieve("Webhook retry policy"))
    assert any(
        h.article_id == "1002"
        for h in retriever.retrieve("Configure CNAME records for custom domains")
    )


def test_post_ingestion_run_execute_sync_and_status_endpoint(
    db_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    base = "https://sync.example.com"
    sitemap_url = f"{base}/support/sitemap.xml"
    article_url = f"{base}/support/solutions/articles/555-sync-test"

    def sync_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == sitemap_url:
            return httpx.Response(200, text=_sitemap([(article_url, "2026-12-01T00:00:00Z")]))
        return httpx.Response(404)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == f"{base}/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(
            200,
            text="<html><body><article id='article-body'><h1>Sync Test</h1><p>Body text.</p></article></body></html>",
        )

    retriever = HybridRetriever(
        backend=ChromaVectorBackend(persist_path=tmp_path / "chroma_sync"),
        embedder=LocalHashingEmbeddingProvider(dimension=384),
    )
    app = create_app()

    def _override_db():
        with db_session_factory() as s:
            yield s

    def _override_pipeline():
        with db_session_factory() as s:
            yield IncrementalIngestionPipeline(
                db=s,
                retriever=retriever,
                crawler_config=CrawlerConfig(max_pages=5, rate_limit_seconds=0.0),
                sleep_fn=_noop_sleep,
                sync_transport=httpx.MockTransport(sync_handler),
                async_transport=httpx.MockTransport(async_handler),
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_ingestion_pipeline] = _override_pipeline

    with TestClient(app) as client:
        resp = client.post(
            "/ingestion/run",
            json={
                "seed_urls": [sitemap_url],
                "source_label": "sync-api",
                "max_pages": 5,
                "dry_run": False,
                "execute_sync": True,
            },
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "completed"
        assert data["summary"]["added"] == 1

        status_resp = client.get(f"/ingestion/status?run_id={data['run_id']}")
        assert status_resp.status_code == 200
        assert status_resp.json()["latest_run"]["summary"]["added"] == 1
