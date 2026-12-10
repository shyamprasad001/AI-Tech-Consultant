"""Tests for multimodal screenshot fetching, Claude vision UI extraction, uncertainty, and indexing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from sqlalchemy.orm import Session

from app.models import ImageAssetRecord
from ingestion.extractor import ArticleExtractor
from multimodal.vision import ClaudeVisionClient, ImageFetcher, ImageInspectionService
from retrieval.chunker import ContextPreservingChunker
from retrieval.embeddings import LocalHashingEmbeddingProvider
from retrieval.vector_store import ChromaVectorBackend, HybridRetriever, RetrievalConfig


PNG_STUB_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRstub-png-payload"


def test_vision_inspects_screenshots_handles_uncertainty_and_indexes_into_retrieval(
    db_session: Session,
    tmp_path: Path,
) -> None:
    html = """<!DOCTYPE html>
    <html><body><article id="article-body">
      <h1>Configure Custom Sidebar</h1>
      <p>Open Appearance Settings to adjust sidebar layout.</p>
      <p><img src="https://cdn.example.com/screens/sidebar-clear.png" alt="Sidebar panel" /></p>
      <p><img src="https://cdn.example.com/screens/blurry-crop.png" alt="Cropped modal" /></p>
      <p><img src="https://cdn.example.com/private/blocked.png" alt="Restricted" /></p>
    </article></body></html>
    """
    extractor = ArticleExtractor()
    article = extractor.extract(
        html,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/7001-sidebar",
    )
    assert len(article.images) == 3

    def fetch_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://cdn.example.com/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if url.endswith("sidebar-clear.png") or url.endswith("blurry-crop.png"):
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG_STUB_BYTES)
        return httpx.Response(404)

    vision_calls = 0

    def vision_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vision_calls
        vision_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        text_prompt = body["messages"][0]["content"][1]["text"]

        if "Sidebar panel" in text_prompt:
            result = {
                "description": "Admin panel showing Sidebar Width dropdown and Toggle Sticky Position switch.",
                "ui_labels": ["Sidebar Width", "Toggle Sticky Position", "Save Layout"],
                "steps_or_controls": ["Select 320px from Sidebar Width", "Click Save Layout"],
                "uncertain": False,
                "uncertainty_notes": None,
                "confidence": 0.93,
            }
        else:
            result = {
                "description": "Partially visible modal dialog; right-hand toggle label is cropped and unreadable.",
                "ui_labels": ["Cancel"],
                "steps_or_controls": [],
                "uncertain": True,
                "uncertainty_notes": "Image is cropped on the right edge; secondary toggle text is illegible.",
                "confidence": 0.35,
            }

        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": json.dumps(result)}]},
        )

    fetcher = ImageFetcher(
        user_agent="TestBot/1.0",
        respect_robots_txt=True,
        cache_dir=tmp_path / "img_cache",
        transport=httpx.MockTransport(fetch_handler),
    )
    analyzer = ClaudeVisionClient(
        api_key="test-key",
        model_name="claude-sonnet-4-20250514",
        transport=httpx.MockTransport(vision_handler),
    )
    service = ImageInspectionService(db=db_session, fetcher=fetcher, analyzer=analyzer)

    results = service.inspect_article_images(article)
    assert len(results) == 3
    assert vision_calls == 2  # robots-disallowed image was never fetched or sent to vision

    by_id = {r.image_id: r for r in results}
    clear_res = by_id["img-7001-0"]
    uncertain_res = by_id["img-7001-1"]
    blocked_res = by_id["img-7001-2"]

    assert clear_res.status == "described"
    assert clear_res.uncertain is False
    assert "Sidebar Width" in clear_res.ui_labels
    assert clear_res.local_path and Path(clear_res.local_path).exists()

    assert uncertain_res.status == "uncertain"
    assert uncertain_res.uncertain is True
    assert "cropped" in (uncertain_res.uncertainty_notes or "").lower()

    assert blocked_res.status == "skipped_robots"
    assert db_session.get(ImageAssetRecord, "img-7001-0") is not None

    # Enrich chunks and verify screenshot UI labels are searchable via retrieval
    chunks = ContextPreservingChunker().chunk_article(article)
    enriched_chunks = service.enrich_chunks(article.article_id, chunks)
    assert enriched_chunks[0].image_refs[0].vision_description is not None

    retriever = HybridRetriever(
        backend=ChromaVectorBackend(persist_path=tmp_path / "chroma"),
        embedder=LocalHashingEmbeddingProvider(dimension=384),
        config=RetrievalConfig(search_mode="hybrid", min_relevance_score=0.1),
    )
    retriever.index_article_chunks(article.article_id, enriched_chunks)

    hits = retriever.retrieve("Toggle Sticky Position Save Layout")
    assert hits
    assert hits[0].article_id == "7001"
    assert hits[0].image_refs[0]["ui_labels"] == [
        "Sidebar Width",
        "Toggle Sticky Position",
        "Save Layout",
    ]
