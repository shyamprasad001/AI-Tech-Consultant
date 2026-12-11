"""Pytest configuration and isolated fixtures for Task 3 Meeting-to-Scope."""

from __future__ import annotations

from collections.abc import Generator
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

TASK3_ROOT = Path(__file__).resolve().parents[1]
if str(TASK3_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK3_ROOT))

from agents.pipeline import TranscriptToScopePipeline  # noqa: E402
from app.api import create_task3_app, get_scope_pipeline  # noqa: E402
from app.config import MeetingScopeSettings, get_settings  # noqa: E402
from app.database import Task3Base, create_task3_engine, get_task3_db, init_task3_db  # noqa: E402


@pytest.fixture()
def task3_session_factory(tmp_path: Path) -> Generator[sessionmaker[Session], None, None]:
    """Provide an isolated temporary SQLite sessionmaker for Task 3."""
    db_path = tmp_path / "test_meeting_to_scope.db"
    test_engine = create_task3_engine(database_url=f"sqlite:///{db_path.as_posix()}")
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    init_task3_db(test_engine)
    yield TestingSessionLocal
    Task3Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def make_task3_client(
    task3_session_factory: sessionmaker[Session],
    *,
    task1_transport: httpx.AsyncBaseTransport | None = None,
) -> TestClient:
    """Build an isolated FastAPI TestClient for Task 3 with mocked Task 1 HTTP transport."""
    if task1_transport is None:
        def default_task1(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/query":
                q = json.loads(request.content.decode("utf-8"))["query"].lower()
                if "open graph" in q or "social" in q:
                    return httpx.Response(
                        200,
                        json={
                            "query": q,
                            "answer": "Configure Social Media Sharing Image in General Settings > Social Media Tab.",
                            "grounded": True,
                            "citations": [
                                {
                                    "document_id": "12000000520",
                                    "title": "Social Media Sharing Image",
                                    "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000520",
                                    "section": "Social Media Tab",
                                    "excerpt": "Built-in setting under General Settings.",
                                    "relevance_score": 0.92,
                                }
                            ],
                            "image_references": [],
                            "insufficient_evidence": False,
                        },
                    )
                if "saved search" in q or "sticky" in q:
                    return httpx.Response(
                        200,
                        json={
                            "query": q,
                            "answer": "Requires custom development via webhooks/API.",
                            "grounded": True,
                            "citations": [
                                {
                                    "document_id": "9001",
                                    "title": "Custom Extensions Guide",
                                    "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/9001",
                                    "section": "Custom API",
                                    "excerpt": "Not natively built in; requires custom code.",
                                    "relevance_score": 0.85,
                                }
                            ],
                            "image_references": [],
                            "insufficient_evidence": False,
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "query": q,
                        "answer": "Supported with add-on configuration; multi-category filtering has a documented limitation.",
                        "grounded": True,
                        "citations": [
                            {
                                "document_id": "12000000821",
                                "title": "Multi Location Add-on",
                                "source_url": "https://support.brilliantdirectories.com/support/solutions/articles/12000000821",
                                "section": "Location Search",
                                "excerpt": "Add-on required with filter limitation.",
                                "relevance_score": 0.86,
                            }
                        ],
                        "image_references": [],
                        "insufficient_evidence": False,
                    },
                )
            return httpx.Response(404)

        task1_transport = httpx.MockTransport(default_task1)

    settings = MeetingScopeSettings(
        _env_file=None,
        ANTHROPIC_API_KEY=None,
        TASK1_BASE_URL="http://task1.local",
        PROPOSAL_HOURLY_RATE=150.0,
        PROPOSAL_CURRENCY="USD",
    )
    app = create_task3_app()

    def _override_db():
        with task3_session_factory() as db:
            yield db

    def _override_pipeline() -> TranscriptToScopePipeline:
        return TranscriptToScopePipeline.from_settings(
            settings,
            task1_transport=task1_transport,
            use_claude=False,
        )

    app.dependency_overrides[get_task3_db] = _override_db
    app.dependency_overrides[get_scope_pipeline] = _override_pipeline
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)
