"""Tests for embeddings, upsert/update/delete hygiene, and semantic/keyword/hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from retrieval.chunker import ArticleChunk, ChunkImageRef
from retrieval.embeddings import LocalHashingEmbeddingProvider
from retrieval.vector_store import (
    ChromaVectorBackend,
    HybridRetriever,
    RetrievalConfig,
    SQLiteVectorBackend,
)


def _make_chunk(
    article_id: str,
    chunk_index: int,
    *,
    title: str,
    section: str,
    content: str,
    image_refs: list[ChunkImageRef] | None = None,
) -> ArticleChunk:
    return ArticleChunk(
        chunk_id=f"{article_id}::chunk::{chunk_index}",
        article_id=article_id,
        article_title=title,
        source_url=f"https://support.brilliantdirectories.com/support/solutions/articles/{article_id}-doc",
        section_heading=section,
        heading_hierarchy=[title, section],
        chunk_index=chunk_index,
        content=content,
        char_count=len(content),
        lastmod="2026-12-01T00:00:00+00:00",
        content_sha256=f"sha-{article_id}-{chunk_index}",
        image_refs=image_refs or [],
    )


def test_embedding_upsert_update_and_delete_removes_stale_chunks_chroma(tmp_path: Path) -> None:
    backend = ChromaVectorBackend(persist_path=tmp_path / "chroma")
    embedder = LocalHashingEmbeddingProvider(dimension=384)
    retriever = HybridRetriever(backend=backend, embedder=embedder)

    # Initial indexing of 2 chunks for article 101
    c0 = _make_chunk(
        "101",
        0,
        title="Email Accounts",
        section="SMTP Setup",
        content="Configure SMTP relay credentials and port 587 for outbound emails.",
    )
    c1 = _make_chunk(
        "101",
        1,
        title="Email Accounts",
        section="Legacy POP3",
        content="Legacy POP3 polling uses port 110 and is deprecated.",
    )
    assert retriever.index_article_chunks("101", [c0, c1]) == 2
    assert retriever.count() == 2

    # Update article 101 to only 1 chunk: stale chunk 101::chunk::1 must be purged
    c0_updated = _make_chunk(
        "101",
        0,
        title="Email Accounts",
        section="SMTP Setup",
        content="Configure TLS SMTP relay on port 587 with DKIM signing enabled.",
    )
    assert retriever.index_article_chunks("101", [c0_updated]) == 1
    assert retriever.count() == 1

    hits = retriever.retrieve("Legacy POP3 port 110", top_k=5)
    assert all(hit.chunk_id != "101::chunk::1" for hit in hits)

    # Deactivate / delete article 101 -> 0 active chunks remain
    assert retriever.deactivate_article("101") == 1
    assert retriever.count() == 0
    assert retriever.retrieve("SMTP relay port 587", top_k=5) == []


def test_sqlite_backend_supports_semantic_keyword_and_hybrid_modes(db_session: Session) -> None:
    backend = SQLiteVectorBackend(db=db_session)
    embedder = LocalHashingEmbeddingProvider(dimension=384)
    retriever = HybridRetriever(backend=backend, embedder=embedder)

    image_ref = ChunkImageRef(
        image_id="img-202-0",
        image_url="https://cdn.example.com/social-sharing.png",
        alt_text="Social media OG image upload panel",
        caption="Open Graph social share preview",
        inline_position=2,
        section_heading="Social Media Tab",
        surrounding_context="Section: Social Media Tab | Before: Upload a 1200x630 Open Graph PNG.",
    )

    chunks = [
        _make_chunk(
            "202",
            0,
            title="Social Media Sharing Image",
            section="Social Media Tab",
            content="Navigate to General Settings > Social Media Tab to upload your site share logo.",
            image_refs=[image_ref],
        ),
        _make_chunk(
            "303",
            0,
            title="Database Administration",
            section="SQL SELECT Queries",
            content="Use SELECT member_id, email FROM users_data WHERE active = 1 to inspect members.",
        ),
    ]
    retriever.index_article_chunks("202", [chunks[0]])
    retriever.index_article_chunks("303", [chunks[1]])
    assert retriever.count() == 2

    # Compare all three retrieval modes on a specific query
    for mode in ("semantic", "keyword", "hybrid"):
        hits = retriever.retrieve(
            "Open Graph 1200x630 Social Media Tab upload",
            top_k=2,
            config=RetrievalConfig(search_mode=mode, min_relevance_score=0.05),
        )
        assert hits, f"Expected hits for mode={mode}"
        assert hits[0].article_id == "202"
        assert hits[0].image_refs and hits[0].image_refs[0]["image_id"] == "img-202-0"

    # Metadata filter scopes strictly to matching article_id
    filtered = retriever.retrieve(
        "General Settings Social Media",
        top_k=5,
        metadata_filters={"article_id": "303"},
        config=RetrievalConfig(search_mode="hybrid", min_relevance_score=0.0),
    )
    assert all(h.article_id == "303" for h in filtered)

    # Delete removes from SQLite store cleanly
    assert retriever.delete_article("202") == 1
    assert retriever.count() == 1
