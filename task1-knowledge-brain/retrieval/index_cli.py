"""CLI helper to embed and index stored SQLite article chunks into the retrieval store."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

TASK1_ROOT = Path(__file__).resolve().parents[1]
if str(TASK1_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK1_ROOT))

from app.config import get_settings  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from retrieval.embeddings import LocalHashingEmbeddingProvider, create_embedding_provider  # noqa: E402
from retrieval.vector_store import RetrievalConfig, create_retriever  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Index chunked articles from SQLite into the configured vector store.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Override embedding provider (e.g., local-hashing or sentence-transformers).",
    )
    parser.add_argument(
        "--backend",
        choices=["chroma", "sqlite"],
        default=None,
        help="Override vector store backend (chroma or sqlite).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of articles to index.",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Optional smoke-test retrieval query after indexing.",
    )
    args = parser.parse_args(argv)

    init_db()
    settings = get_settings()
    if args.backend:
        settings = settings.model_copy(update={"vector_store_backend": args.backend})
    if args.provider:
        settings = settings.model_copy(update={"embedding_provider": args.provider})

    embedder = (
        LocalHashingEmbeddingProvider(dimension=settings.embedding_dimension)
        if settings.embedding_provider == "local-hashing"
        else create_embedding_provider(settings)
    )

    with SessionLocal() as db:
        retriever = create_retriever(db=db, settings=settings, embedder=embedder)
        articles_indexed, chunks_indexed = retriever.index_from_sqlite_chunks(
            db,
            limit=args.limit,
        )
        print(
            f"Indexed {chunks_indexed} chunks across {articles_indexed} articles "
            f"(backend={settings.vector_store_backend}, embedder={embedder.model_name}, "
            f"active_total={retriever.count()})."
        )

        if args.search:
            hits = retriever.retrieve(
                args.search,
                top_k=3,
                config=RetrievalConfig.from_settings(settings),
            )
            print(f"Top {len(hits)} hits for {args.search!r}:")
            for hit in hits:
                print(
                    f"  - [{hit.score:.3f}] {hit.chunk_id} | {hit.article_title} > "
                    f"{hit.section_heading} ({hit.source_url})"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
