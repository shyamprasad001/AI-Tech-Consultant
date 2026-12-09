"""Tests for section-aware chunking, table/list preservation, image links, and re-chunking idempotency."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.models import ManifestEntryRecord
from ingestion.extractor import ArticleExtractor
from retrieval.chunker import (
    ArticleChunkStore,
    ChunkingConfig,
    ContextPreservingChunker,
    process_manifest_articles,
)


RICH_ARTICLE_HTML = """<!DOCTYPE html>
<html>
<body>
  <article id="article-body">
    <h1>Custom Domain SSL Setup</h1>
    <p>Custom domains require DNS verification before SSL activation.</p>

    <h2>Prerequisites and Steps</h2>
    <p>Ensure you have completed these prerequisites before starting:</p>
    <ol>
      <li>Access to your domain registrar DNS panel</li>
      <li>A valid CNAME pointing to the platform edge host</li>
      <li>Disable conflicting proxy rules temporarily</li>
    </ol>
    <p>Open Domain Settings in the admin dashboard.</p>
    <p><img src="https://cdn.example.com/images/domain-ssl.png" alt="Domain SSL panel" /></p>
    <p>Click Verify DNS to trigger certificate issuance.</p>

    <h2>DNS Record Reference</h2>
    <table>
      <thead>
        <tr><th>Record Type</th><th>Host</th><th>Target</th><th>TTL</th></tr>
      </thead>
      <tbody>
        <tr><td>CNAME</td><td>www</td><td>edge-01.example.net</td><td>300</td></tr>
        <tr><td>A</td><td>@</td><td>192.0.2.10</td><td>300</td></tr>
        <tr><td>TXT</td><td>_acme</td><td>token-alpha-001</td><td>300</td></tr>
        <tr><td>TXT</td><td>_verify</td><td>token-beta-002</td><td>300</td></tr>
        <tr><td>CNAME</td><td>portal</td><td>edge-02.example.net</td><td>300</td></tr>
      </tbody>
    </table>

    <h2>Troubleshooting Notes</h2>
    <p>First paragraph explaining DNS propagation delays across regional resolvers and ISP caches in detail.</p>
    <p>Second paragraph explaining how to inspect CAA records when Let's Encrypt issuance returns a policy error.</p>
    <p>Third paragraph explaining how to clear browser HSTS cache after replacing an expired TLS certificate.</p>
  </article>
</body>
</html>
"""


def test_chunker_preserves_heading_boundaries_prerequisites_and_image_refs() -> None:
    extractor = ArticleExtractor()
    article = extractor.extract(
        RICH_ARTICLE_HTML,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/12000999001-custom-domain-ssl",
        lastmod="2026-12-05T00:00:00+00:00",
    )

    chunker = ContextPreservingChunker(
        ChunkingConfig(target_chunk_chars=650, max_chunk_chars=900, overlap_chars=80)
    )
    chunks = chunker.chunk_article(article)

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Every chunk has complete metadata
    for chunk in chunks:
        assert chunk.article_id == "12000999001"
        assert chunk.article_title == "Custom Domain SSL Setup"
        assert chunk.source_url.endswith("12000999001-custom-domain-ssl")
        assert chunk.section_heading
        assert chunk.lastmod == "2026-12-05T00:00:00+00:00"
        assert chunk.char_count == len(chunk.content)

    # Prerequisites lead-in stays together with its ordered list steps
    prereq_chunks = [c for c in chunks if c.section_heading == "Prerequisites and Steps"]
    assert prereq_chunks
    assert "Ensure you have completed these prerequisites" in prereq_chunks[0].content
    assert "1. Access to your domain registrar DNS panel" in prereq_chunks[0].content

    # Image reference linked to the chunk where the screenshot appears
    chunks_with_images = [c for c in chunks if c.image_refs]
    assert len(chunks_with_images) == 1
    img_ref = chunks_with_images[0].image_refs[0]
    assert img_ref.image_url == "https://cdn.example.com/images/domain-ssl.png"
    assert img_ref.alt_text == "Domain SSL panel"
    assert "Open Domain Settings" in (img_ref.preceding_text or "")
    assert "Click Verify DNS" in (img_ref.following_text or "")


def test_chunker_keeps_table_headers_attached_when_splitting_large_tables() -> None:
    extractor = ArticleExtractor()
    article = extractor.extract(
        RICH_ARTICLE_HTML,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/12000999001-custom-domain-ssl",
    )

    # Tight max_chunk_chars forces the 5-row table to split into multiple chunks
    chunker = ContextPreservingChunker(
        ChunkingConfig(target_chunk_chars=220, max_chunk_chars=260, overlap_chars=40)
    )
    chunks = chunker.chunk_article(article)

    table_chunks = [c for c in chunks if c.section_heading == "DNS Record Reference"]
    assert len(table_chunks) >= 2
    for t_chunk in table_chunks:
        assert "| Record Type | Host | Target | TTL |" in t_chunk.content
        assert "| --- | --- | --- | --- |" in t_chunk.content


def test_chunker_applies_controlled_overlap_within_long_section() -> None:
    extractor = ArticleExtractor()
    article = extractor.extract(
        RICH_ARTICLE_HTML,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/12000999001-custom-domain-ssl",
    )
    chunker = ContextPreservingChunker(
        ChunkingConfig(target_chunk_chars=160, max_chunk_chars=360, overlap_chars=60)
    )
    chunks = chunker.chunk_article(article)

    trouble_chunks = [c for c in chunks if c.section_heading == "Troubleshooting Notes"]
    assert len(trouble_chunks) >= 2
    # Second chunk starts with tail overlap from first chunk in the same section
    assert "ISP caches in detail." in trouble_chunks[1].content


def test_rechunking_replaces_existing_chunks_without_duplication(db_session: Session) -> None:
    url = "https://support.brilliantdirectories.com/support/solutions/articles/12000999001-custom-domain-ssl"
    db_session.add(
        ManifestEntryRecord(
            url=url,
            source_label="test-src",
            state="unchanged",
            lastmod="2026-12-05T00:00:00+00:00",
            crawl_status="fetched",
            raw_payload=RICH_ARTICLE_HTML,
            payload_bytes=len(RICH_ARTICLE_HTML),
        )
    )
    db_session.commit()

    # First pass with small chunks (produces more chunks)
    small_chunker = ContextPreservingChunker(
        ChunkingConfig(target_chunk_chars=250, max_chunk_chars=350, overlap_chars=40)
    )
    articles_1, chunks_1 = process_manifest_articles(
        db_session,
        source_label="test-src",
        chunker=small_chunker,
    )
    assert articles_1 == 1
    assert chunks_1 >= 4

    store = ArticleChunkStore(db_session)
    stored_1 = store.get_article_chunks("12000999001")
    assert len(stored_1) == chunks_1

    # Re-chunk with larger chunks (produces fewer chunks): old trailing chunks must be removed
    large_chunker = ContextPreservingChunker(
        ChunkingConfig(target_chunk_chars=1800, max_chunk_chars=2500, overlap_chars=100)
    )
    articles_2, chunks_2 = process_manifest_articles(
        db_session,
        source_label="test-src",
        chunker=large_chunker,
    )
    assert articles_2 == 1
    assert chunks_2 < chunks_1

    stored_2 = store.get_article_chunks("12000999001")
    assert len(stored_2) == chunks_2
    assert [row.chunk_index for row in stored_2] == list(range(chunks_2))
