"""Pytest fixtures for Task 1 Knowledge Brain API tests."""

from __future__ import annotations

import sys
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

TASK1_ROOT = Path(__file__).resolve().parents[1]
if str(TASK1_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK1_ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.database import Base, create_db_engine, get_db, init_db  # noqa: E402
from app.main import create_app, get_retriever  # noqa: E402
from retrieval.embeddings import LocalHashingEmbeddingProvider  # noqa: E402
from retrieval.vector_store import (  # noqa: E402
    ChromaVectorBackend,
    HybridRetriever,
    RetrievalConfig,
)


@pytest.fixture()
def db_session_factory(tmp_path: Path) -> Generator[sessionmaker[Session], None, None]:
    """Provide an isolated temporary SQLite sessionmaker for unit and API tests."""
    test_db_path = tmp_path / "test_knowledge_brain.db"
    test_engine = create_db_engine(database_url=f"sqlite:///{test_db_path.as_posix()}")
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    init_db(test_engine)
    yield TestingSessionLocal
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


@pytest.fixture()
def db_session(db_session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide an open SQLAlchemy Session backed by an isolated SQLite database."""
    with db_session_factory() as session:
        yield session


@pytest.fixture()
def isolated_chroma_backend(tmp_path: Path) -> ChromaVectorBackend:
    """Provide an isolated per-test ChromaDB backend."""
    return ChromaVectorBackend(persist_path=tmp_path / "chroma_store")


@pytest.fixture()
def client(
    db_session_factory: sessionmaker[Session],
    isolated_chroma_backend: ChromaVectorBackend,
    tmp_path: Path,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient backed by isolated SQLite + Chroma stores."""
    app = create_app()
    embedder = LocalHashingEmbeddingProvider(dimension=384)
    eval_path = tmp_path / "eval_cases.jsonl"
    image_dir = tmp_path / "images"

    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    def override_get_retriever() -> HybridRetriever:
        return HybridRetriever(
            backend=isolated_chroma_backend,
            embedder=embedder,
            config=RetrievalConfig(),
        )

    def override_get_settings() -> Settings:
        return Settings(
            _env_file=None,
            ANTHROPIC_API_KEY=None,
            EMBEDDING_PROVIDER="local-hashing",
            EVAL_CASES_PATH=str(eval_path),
            IMAGE_CACHE_DIR=str(image_dir),
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_retriever] = override_get_retriever
    app.dependency_overrides[get_settings] = override_get_settings

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
