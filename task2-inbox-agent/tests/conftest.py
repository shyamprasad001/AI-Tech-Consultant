"""Pytest configuration and isolated fixtures for Task 2 Inbox Agent."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

TASK2_ROOT = Path(__file__).resolve().parents[1]
if str(TASK2_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK2_ROOT))

from inbox_agent.app import create_task2_app, get_inbox_pipeline  # noqa: E402
from inbox_agent.config import InboxAgentSettings, get_settings  # noqa: E402
from inbox_agent.database import Task2Base, create_task2_engine, get_task2_db, init_task2_db  # noqa: E402
from inbox_agent.pipeline import InboxAgentPipeline  # noqa: E402


@pytest.fixture()
def task2_session_factory(tmp_path: Path) -> Generator[sessionmaker[Session], None, None]:
    """Provide an isolated temporary SQLite sessionmaker for Task 2 tests."""
    db_path = tmp_path / "test_inbox_agent.db"
    test_engine = create_task2_engine(database_url=f"sqlite:///{db_path.as_posix()}")
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    init_task2_db(test_engine)
    yield TestingSessionLocal
    Task2Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


@pytest.fixture()
def task2_db(task2_session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide an open SQLAlchemy Session for Task 2."""
    with task2_session_factory() as session:
        yield session


def make_task2_client(
    task2_session_factory: sessionmaker[Session],
    *,
    task1_transport: httpx.AsyncBaseTransport | None = None,
    autonomy_threshold: int = 20,
) -> TestClient:
    """Build an isolated FastAPI TestClient for Task 2 with mocked Task 1 HTTP transport."""
    if task1_transport is None:
        def default_task1(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/escalations":
                return httpx.Response(201, json={"escalation_id": "t1-esc-900"})
            if request.url.path == "/query":
                return httpx.Response(
                    200,
                    json={
                        "query": "docs",
                        "answer": "Go to General Settings > Social Media Tab to upload your image.",
                        "grounded": True,
                        "confidence": 0.92,
                        "citations": [
                            {
                                "document_id": "12000000520",
                                "title": "Social Media Sharing Image",
                                "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000520",
                                "section": "Social Media Tab",
                                "excerpt": "Upload your image in General Settings.",
                                "relevance_score": 0.9,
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

        task1_transport = httpx.MockTransport(default_task1)

    settings = InboxAgentSettings(
        _env_file=None,
        ANTHROPIC_API_KEY=None,
        TASK1_BASE_URL="http://task1.local",
        TASK1_MAX_RETRIES=0,
        AUTONOMY_STREAK_THRESHOLD=autonomy_threshold,
    )
    app = create_task2_app()

    def _override_db():
        with task2_session_factory() as db:
            yield db

    def _override_pipeline() -> InboxAgentPipeline:
        return InboxAgentPipeline.from_settings(
            settings,
            task1_transport=task1_transport,
            use_claude=False,
        )

    app.dependency_overrides[get_task2_db] = _override_db
    app.dependency_overrides[get_inbox_pipeline] = _override_pipeline
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)
