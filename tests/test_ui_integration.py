"""UI smoke, error-state, and live cross-service HTTP tests for `ui/`."""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterator

from fastapi.testclient import TestClient
import httpx

from ui.app import create_ui_app, get_gateway
from ui.client import BackendGateway
from ui.config import UISettings

ROOT_DIR = Path(__file__).resolve().parents[1]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def test_ui_never_imports_task_internals() -> None:
    """Ensure the UI package communicates strictly over HTTP with zero internal imports."""
    for py_file in (ROOT_DIR / "ui").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "from retrieval" not in text
        assert "from ingestion" not in text
        assert "from inbox_agent" not in text
        assert "from agents" not in text
        assert "from scope_diff" not in text


def _build_mock_ui_client(*, unreachable: bool = False) -> TestClient:
    captured_requests: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if unreachable:
            raise httpx.ConnectError("Connection refused", request=request)

        path = request.url.path
        method = request.method
        captured_requests.append((method, path, request.headers.get("X-Request-ID", "")))

        # Task 1 endpoints
        if path == "/health" and request.url.port == 8001:
            return httpx.Response(200, json={"status": "ok", "service": "task1-knowledge-brain"})
        if method == "POST" and path == "/query":
            body = json.loads(request.content.decode("utf-8"))
            if "unknown" in body.get("query", "").lower():
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Insufficient evidence to verify this setting.",
                        "grounded": False,
                        "confidence": 0.1,
                        "citations": [],
                        "image_references": [],
                        "insufficient_evidence": True,
                        "insufficiency_reason": "no_relevant_evidence",
                        "needs_human": True,
                        "escalation": {
                            "recommended": True,
                            "escalation_id": "esc-ui-1",
                            "reason": "Missing documentation",
                            "priority": "medium",
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": body["query"],
                    "answer": "Enable Advanced Search Filters under Settings > Search Settings.",
                    "grounded": True,
                    "confidence": 0.93,
                    "citations": [
                        {
                            "document_id": "doc-1",
                            "title": "Member Search Configuration",
                            "source_url": "https://support.brilliantdirectories.com/support/search",
                            "section": "Filter Controls",
                            "excerpt": "Navigate to Settings > Search Settings to toggle custom filters.",
                            "relevance_score": 0.91,
                        }
                    ],
                    "image_references": [
                        {
                            "image_id": "img-1",
                            "document_id": "doc-1",
                            "image_url": "https://support.brilliantdirectories.com/images/search-ui.png",
                            "caption": "Screenshot shows the Enable Search Filters toggle in green.",
                            "alt_text": "Search Settings panel screenshot",
                            "page_or_section": "Filter Controls",
                        }
                    ],
                    "insufficient_evidence": False,
                    "insufficiency_reason": None,
                    "needs_human": False,
                    "escalation": {"recommended": False},
                    "model_used": "claude-sonnet-4-20250514",
                },
            )
        if method == "GET" and path == "/ingestion/status":
            return httpx.Response(
                200,
                json={
                    "total_runs": 1,
                    "runs": [
                        {
                            "run_id": "run-abc123456789",
                            "status": "completed",
                            "source_label": "brilliant-directories-docs",
                            "version_number": 3,
                            "pages_discovered": 15,
                            "pages_indexed": 15,
                            "images_extracted": 4,
                            "summary": {"added": 2, "updated": 1, "removed": 0, "failed": 0},
                        }
                    ],
                },
            )
        if method == "POST" and path == "/ingestion/run":
            return httpx.Response(
                202,
                json={"run_id": "run-new-99", "status": "completed", "message": "Ingestion done."},
            )
        if method == "GET" and path == "/escalations":
            return httpx.Response(
                200,
                json={
                    "total": 1,
                    "items": [
                        {
                            "escalation_id": "esc-ui-1",
                            "status": "open",
                            "priority": "medium",
                            "query": "How do unknown custom SSO hooks work?",
                            "reason": "Missing docs",
                        }
                    ],
                },
            )
        if method == "POST" and path == "/escalations/esc-ui-1/resolve":
            return httpx.Response(
                200,
                json={
                    "escalation_id": "esc-ui-1",
                    "status": "resolved",
                    "knowledge_record_id": "krec-sso-99",
                },
            )

        # Task 2 endpoints
        if path == "/health" and request.url.port == 8002:
            return httpx.Response(200, json={"status": "ok", "service": "task2-inbox-agent"})
        if method == "GET" and path == "/dataset/samples":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "email-001",
                        "sender_email": "dana@example.com",
                        "sender_name": "Dana",
                        "subject": "How do I update search filters?",
                        "body": "Where can I configure custom member search filters?",
                        "category": "how_to_question",
                        "risk_level": "low",
                    }
                ],
            )
        if method == "GET" and path == "/autonomy/status":
            return httpx.Response(
                200,
                json={
                    "threshold": 20,
                    "categories": [
                        {
                            "category": "how_to_question",
                            "consecutive_unedited_count": 7,
                            "threshold": 20,
                            "eligible_for_autonomy": False,
                            "autonomy_enabled": False,
                            "high_risk_locked": False,
                        },
                        {
                            "category": "refund_cancellation",
                            "consecutive_unedited_count": 0,
                            "threshold": 20,
                            "eligible_for_autonomy": False,
                            "autonomy_enabled": False,
                            "high_risk_locked": True,
                        },
                    ],
                },
            )
        if method == "GET" and path == "/reviews":
            return httpx.Response(
                200,
                json={
                    "total": 1,
                    "items": [
                        {
                            "review_id": "rev-ui-1",
                            "email_id": "email-001",
                            "sender_email_redacted": "d***@example.com",
                            "sender_name": "Dana",
                            "subject": "How do I update search filters?",
                            "body": "Where can I configure custom member search filters?",
                            "predicted_category": "how_to_question",
                            "predicted_urgency": "normal",
                            "predicted_risk_level": "low",
                            "request_summary": "[how_to_question] Search filters setup",
                            "generated_draft": "Go to Settings > Search Settings.",
                            "sources": [
                                {
                                    "title": "Member Search Configuration",
                                    "source_url": "https://support.brilliantdirectories.com/support/search",
                                    "section": "Filter Controls",
                                    "relevance_score": 0.91,
                                }
                            ],
                            "guardrail_flags": [],
                            "knowledge_brain_status": "grounded",
                            "requires_human_approval": True,
                            "next_action_or_followup": "Ready for consultant review.",
                            "approval_outcome": "pending",
                            "prompt_version": "v1",
                        }
                    ],
                },
            )
        if method == "GET" and path == "/prompts/versions":
            return httpx.Response(
                200,
                json=[
                    {
                        "version_id": "pv-1",
                        "version_number": 1,
                        "status": "active",
                        "learned_patterns": [],
                        "source_correction_count": 0,
                        "eval_score": 0.95,
                    }
                ],
            )
        if method == "GET" and path == "/outbound-logs":
            return httpx.Response(200, json=[])
        if method == "POST" and path == "/emails/ingest":
            return httpx.Response(
                201,
                json={
                    "review": {
                        "review_id": "rev-ui-1",
                        "predicted_category": "how_to_question",
                        "knowledge_brain_status": "grounded",
                    }
                },
            )
        if method == "POST" and path == "/reviews/rev-ui-1/action":
            return httpx.Response(
                200,
                json={"review": {"review_id": "rev-ui-1", "approval_outcome": "approved_as_is"}},
            )

        # Task 3 endpoints
        if path == "/health" and request.url.port == 8003:
            return httpx.Response(200, json={"status": "ok", "service": "task3-meeting-to-scope"})
        if method == "GET" and path == "/transcripts":
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "meeting_a_website_improvements.txt",
                        "meeting_id": "meeting-a",
                        "project_id": "proj-web",
                        "title": "Website Improvements Discovery",
                        "meeting_date": "2026-12-01",
                    },
                    {
                        "filename": "meeting_c_website_followup.txt",
                        "meeting_id": "meeting-c",
                        "project_id": "proj-web",
                        "title": "Follow-Up & Change Request",
                        "meeting_date": "2026-12-08",
                    },
                ],
            )
        if method == "GET" and path == "/projects":
            return httpx.Response(
                200,
                json=[
                    {
                        "project_id": "proj-web",
                        "project_title": "Website Improvements",
                        "version_count": 1,
                        "latest_version_id": "proj-web::v1",
                        "latest_version_number": 1,
                        "latest_status": "draft",
                        "approved_version_id": None,
                        "approved_version_number": None,
                        "released_to_client": False,
                    }
                ],
            )
        if method == "GET" and path == "/projects/proj-web/versions":
            return httpx.Response(
                200,
                json={
                    "project_id": "proj-web",
                    "active_approved_version_id": None,
                    "versions": [
                        {
                            "version_id": "proj-web::v1",
                            "project_id": "proj-web",
                            "version_number": 1,
                            "status": "draft",
                            "reviewed_by": None,
                            "review_notes": None,
                            "released_to_client": False,
                            "package": {
                                "project_view": {
                                    "explicit_requirements_count": 1,
                                    "inferred_requirements_count": 1,
                                    "current_target_date": "2027-01-15",
                                    "requirements": [
                                        {
                                            "requirement_id": "REQ-01",
                                            "description": "Enable faceted member search filters",
                                            "is_inferred": False,
                                            "priority": "must_have",
                                            "status": "confirmed",
                                            "source_ref": {
                                                "meeting_id": "meeting-a",
                                                "timestamp_start": "00:02:15",
                                                "speaker": "Client",
                                                "quote": "Members need instant location and category filters.",
                                            },
                                        },
                                        {
                                            "requirement_id": "REQ-02",
                                            "description": "Add automated nightly search cache warmup",
                                            "is_inferred": True,
                                            "priority": "should_have",
                                            "status": "unclear",
                                            "source_ref": {
                                                "meeting_id": "meeting-a",
                                                "timestamp_start": "00:05:10",
                                                "speaker": "Consultant",
                                                "quote": "May require background job for large directories.",
                                            },
                                        },
                                    ],
                                },
                                "feasibility_report": {
                                    "task1_reachable": True,
                                    "items": [
                                        {
                                            "requirement_id": "REQ-01",
                                            "classification": "existing_configuration",
                                            "requires_expert_verification": False,
                                            "rationale": "Built-in search add-on configuration.",
                                            "citations": [
                                                {
                                                    "title": "Member Search Configuration",
                                                    "source_url": "https://support.brilliantdirectories.com/support/search",
                                                }
                                            ],
                                            "error_detail": None,
                                        },
                                        {
                                            "requirement_id": "REQ-02",
                                            "classification": "needs_clarification",
                                            "requires_expert_verification": True,
                                            "rationale": "Requires clarification with engineering.",
                                            "citations": [],
                                            "error_detail": None,
                                        },
                                    ],
                                },
                                "scope_of_work": {
                                    "project_title": "Website Improvements",
                                    "project_objective": "Improve member search discovery.",
                                    "current_problem": "Legacy directory lacks category filters.",
                                    "proposed_solution": "Enable configurable filters and verify cache warmup.",
                                    "deliverables": [
                                        {
                                            "deliverable_id": "DEL-01",
                                            "title": "Faceted Search Setup",
                                            "feasibility_category": "existing_configuration",
                                            "acceptance_criteria": ["Filters return matching members in <500ms."],
                                        }
                                    ],
                                    "exclusions": ["Mobile native app development"],
                                },
                                "estimates": {
                                    "total_low_hours": 10.0,
                                    "total_likely_hours": 14.0,
                                    "total_high_hours": 20.0,
                                    "uncertainty_summary": "REQ-02 pending clarification.",
                                    "tasks": [
                                        {
                                            "title": "Configure Search Add-On",
                                            "category": "backend",
                                            "deliverable_id": "DEL-01",
                                            "low_hours": 4.0,
                                            "likely_hours": 6.0,
                                            "high_hours": 8.0,
                                            "confidence_level": "high",
                                        }
                                    ],
                                },
                                "proposal": {
                                    "proposal_title": "Website Improvements Proposal",
                                    "executive_summary": "Phased improvements for member search.",
                                    "problem_and_solution": "Resolves slow member discovery.",
                                    "timeline_and_milestones": [
                                        {"milestone_name": "Phase 1 Search", "target_window": "Week 1-2"}
                                    ],
                                    "effort_and_pricing": {"currency": "USD", "likely_total": 2100.0},
                                    "approval_and_next_steps": "Sign off on v1 before work begins.",
                                },
                            },
                            "change_report": {
                                "baseline_version_number": 1,
                                "counts_by_category": {
                                    "added": 1,
                                    "modified": 0,
                                    "removed": 1,
                                    "potentially_out_of_scope": 0,
                                    "unresolved_conflicts": 1,
                                },
                                "estimate_diff": {
                                    "baseline_likely_hours": 14.0,
                                    "revised_likely_hours": 18.0,
                                    "delta_likely_hours": 4.0,
                                },
                                "previous_target_date": "2027-01-15",
                                "revised_target_date": "2027-02-01",
                                "summary": "Added VIP badge filter, removed banner carousel, shifted date.",
                                "items": [
                                    {
                                        "category": "added",
                                        "title": "VIP Badge Filter",
                                        "description": "Requested in Meeting C.",
                                        "impact_notes": "+4 likely hours.",
                                        "source_refs": [
                                            {
                                                "timestamp_start": "00:01:40",
                                                "speaker": "Client",
                                                "quote": "Please also add a VIP badge filter.",
                                            }
                                        ],
                                    }
                                ],
                            },
                        }
                    ],
                    "audit_events": [
                        {
                            "event_type": "draft_created",
                            "version_id": "proj-web::v1",
                            "actor": "lead-architect",
                        }
                    ],
                },
            )
        if method == "POST" and path == "/projects/proj-web/followup-diff":
            return httpx.Response(
                409,
                json={"detail": "No approved baseline exists for project 'proj-web'."},
            )
        if method == "POST" and path == "/versions/proj-web::v1/release":
            return httpx.Response(
                403,
                json={"detail": "Cannot release unapproved scope version 'proj-web::v1'."},
            )
        if method == "POST" and path == "/projects/drafts":
            return httpx.Response(
                201,
                json={"project_id": "proj-web", "version_id": "proj-web::v1", "version_number": 1},
            )

        return httpx.Response(404, json={"detail": f"Mock unhandled: {method} {path}"})

    transport = httpx.MockTransport(handler)
    settings = UISettings(
        task1_base_url="http://127.0.0.1:8001",
        task2_base_url="http://127.0.0.1:8002",
        task3_base_url="http://127.0.0.1:8003",
    )
    gateway = BackendGateway(
        settings,
        task1_transport=transport,
        task2_transport=transport,
        task3_transport=transport,
    )
    app = create_ui_app()
    app.dependency_overrides[get_gateway] = lambda: gateway
    return TestClient(app)


def test_ui_views_render_all_three_workflows_and_actions() -> None:
    """Verify Knowledge, Inbox, and Scope UI pages render answers, images, streaks, diffs, and gates."""
    client = _build_mock_ui_client(unreachable=False)

    # Root redirect + /health + CSS static asset
    assert client.get("/", follow_redirects=False).status_code == 302
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/static/styles.css").status_code == 200

    # 1. Knowledge Brain: grounded answer, citation URL, screenshot reference/caption, ingestion
    kb_resp = client.post(
        "/knowledge/query",
        data={"query": "How do I configure custom search filters?", "top_k": "5", "include_images": "true"},
    )
    assert kb_resp.status_code == 200
    assert "Enable Advanced Search Filters" in kb_resp.text
    assert "Member Search Configuration" in kb_resp.text
    assert "Screenshot shows the Enable Search Filters toggle in green." in kb_resp.text
    assert "search-ui.png" in kb_resp.text
    assert "run-abc12345" in kb_resp.text

    # Insufficient evidence -> escalation alert
    gap_resp = client.post(
        "/knowledge/query",
        data={"query": "Tell me about unknown custom hook behavior", "top_k": "5"},
    )
    assert gap_resp.status_code == 200
    assert "Insufficient Evidence" in gap_resp.text
    assert "esc-ui-1" in gap_resp.text

    # Resolve escalation
    res_esc = client.post(
        "/knowledge/escalations/esc-ui-1/resolve",
        data={
            "resolved_by": "consultant-1",
            "approved_answer": "Verified answer",
            "resolution_notes": "Checked docs",
            "verified_sources": "https://support.brilliantdirectories.com/support/sso",
            "knowledge_scope": "global",
            "publish_to_knowledge_base": "true",
        },
        follow_redirects=True,
    )
    assert res_esc.status_code == 200
    assert "krec-sso-99" in res_esc.text

    # 2. Inbox Review: 20-draft rule, high-risk locks, citations, actions, prompt versions
    inbox_resp = client.get("/inbox")
    assert inbox_resp.status_code == 200
    assert "7 / 20" in inbox_resp.text
    assert "Locked" in inbox_resp.text
    assert "Member Search Configuration" in inbox_resp.text
    assert "Go to Settings &gt; Search Settings." in inbox_resp.text

    ingest_resp = client.post("/inbox/ingest", data={"sample_id": "email-001"}, follow_redirects=True)
    assert ingest_resp.status_code == 200
    assert "rev-ui-1" in ingest_resp.text

    action_resp = client.post(
        "/inbox/reviews/rev-ui-1/action",
        data={"action": "approve_as_is", "reviewer_id": "lead"},
        follow_redirects=True,
    )
    assert action_resp.status_code == 200
    assert "approved_as_is" in action_resp.text

    # 3. Scope & Proposal Builder: explicit vs inferred, feasibility, diff table, blocked release
    scope_resp = client.get("/scope")
    assert scope_resp.status_code == 200
    assert "Enable faceted member search filters" in scope_resp.text
    assert "existing_configuration" in scope_resp.text
    assert "VIP Badge Filter" in scope_resp.text
    assert "4.0h / 6.0h / 8.0h" in scope_resp.text
    assert "Human Approval Gate active" in scope_resp.text

    # File upload draft submission
    upload_resp = client.post(
        "/scope/drafts",
        files={"transcript_file": ("custom.txt", b"[00:01] Client: Need custom dashboard.", "text/plain")},
        data={"created_by": "architect"},
        follow_redirects=True,
    )
    assert upload_resp.status_code == 200
    assert "proj-web" in upload_resp.text

    # Release gate blocked cleanly with explicit message
    blocked_resp = client.post(
        "/scope/versions/proj-web::v1/release",
        data={"project_id": "proj-web", "actor": "sales"},
        follow_redirects=True,
    )
    assert blocked_resp.status_code == 200
    assert "Release blocked:" in blocked_resp.text


def test_ui_surfaces_explicit_backend_unavailable_errors() -> None:
    """Verify UI displays explicit unavailable alerts when backends are down instead of crashing."""
    client = _build_mock_ui_client(unreachable=True)

    r1 = client.get("/knowledge")
    r2 = client.get("/inbox")
    r3 = client.get("/scope")

    assert r1.status_code == 200
    assert "Knowledge service unavailable" in r1.text

    assert r2.status_code == 200
    assert "Inbox service unavailable" in r2.text

    assert r3.status_code == 200
    assert "Scope service unavailable" in r3.text


@contextmanager
def _mock_anthropic_server() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/messages":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            user_prompt = ""
            for msg in payload.get("messages", []):
                if msg.get("role") == "user":
                    c = msg.get("content", "")
                    user_prompt = c if isinstance(c, str) else ""
            chunks = re.findall(r'<chunk\s+id="([^"]+)"[^>]*>(.*?)</chunk>', user_prompt, flags=re.DOTALL)
            if chunks:
                cid, cbody = chunks[0]
                structured = {
                    "answer": f"Grounded guidance: {' '.join(cbody.split())[:220]}",
                    "sufficient_evidence": True,
                    "insufficiency_reason": None,
                    "cited_chunk_ids": [cid],
                    "confidence": 0.9,
                }
            else:
                structured = {
                    "answer": "Insufficient evidence.",
                    "sufficient_evidence": False,
                    "insufficiency_reason": "no_relevant_evidence",
                    "cited_chunk_ids": [],
                    "confidence": 0.1,
                }
            resp = json.dumps(
                {
                    "id": "msg_ui_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": payload.get("model", "claude-sonnet-4-20250514"),
                    "content": [{"type": "text", "text": json.dumps(structured)}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def _spawn_uvicorn(
    app_target: str,
    app_dir: Path,
    port: int,
    env: dict[str, str],
    log_path: Path | None = None,
) -> Iterator[str]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        app_target,
        "--app-dir",
        str(app_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    log_ctx = (
        open(log_path, "w+", encoding="utf-8")
        if log_path is not None
        else tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    )
    with log_ctx as log_file:
        proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True)
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 20.0
            with httpx.Client(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        log_file.seek(0)
                        raise RuntimeError(f"{url} exited early ({proc.returncode}): {log_file.read()}")
                    try:
                        if client.get(f"{url}/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.2)
                else:
                    raise TimeoutError(f"Timed out waiting for {url}/health")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()


def test_live_ui_connected_to_real_backends(tmp_path: Path) -> None:
    """Smoke-test the UI HTTP server connected end-to-end to real Task 1, Task 2, and Task 3 APIs."""
    p1, p2, p3, p_ui = _find_free_port(), _find_free_port(), _find_free_port(), _find_free_port()
    with _mock_anthropic_server() as claude_url:
        base_env = os.environ.copy()
        base_env["APP_ENV"] = "test"

        t1_env = {
            **base_env,
            "ANTHROPIC_API_KEY": "ui-test-key",
            "ANTHROPIC_BASE_URL": claude_url,
            "EMBEDDING_PROVIDER": "local-hashing",
            "EMBEDDING_DIMENSION": "384",
            "VECTOR_STORE_BACKEND": "chroma",
            "VECTOR_STORE_PATH": str(tmp_path / "chroma"),
            "RETRIEVAL_MIN_RELEVANCE_SCORE": "0.05",
            "DATABASE_URL": f"sqlite:///{(tmp_path / 't1.db').as_posix()}",
            "IMAGE_CACHE_DIR": str(tmp_path / "images"),
            "EVAL_CASES_PATH": str(tmp_path / "eval.jsonl"),
        }
        t2_env = {
            **base_env,
            "ANTHROPIC_API_KEY": "",
            "TASK1_BASE_URL": f"http://127.0.0.1:{p1}",
            "TASK2_DATABASE_URL": f"sqlite:///{(tmp_path / 't2.db').as_posix()}",
        }
        t3_env = {
            **base_env,
            "ANTHROPIC_API_KEY": "",
            "TASK1_BASE_URL": f"http://127.0.0.1:{p1}",
            "TASK3_DATABASE_URL": f"sqlite:///{(tmp_path / 't3.db').as_posix()}",
        }
        ui_env = {
            **base_env,
            "UI_PORT": str(p_ui),
            "TASK1_BASE_URL": f"http://127.0.0.1:{p1}",
            "TASK2_BASE_URL": f"http://127.0.0.1:{p2}",
            "TASK3_BASE_URL": f"http://127.0.0.1:{p3}",
        }

        with (
            _spawn_uvicorn("app.main:app", ROOT_DIR / "task1-knowledge-brain", p1, t1_env),
            _spawn_uvicorn("inbox_agent.app:app", ROOT_DIR / "task2-inbox-agent", p2, t2_env),
            _spawn_uvicorn("app.api:app", ROOT_DIR / "task3-meeting-to-scope", p3, t3_env),
            _spawn_uvicorn("ui.app:app", ROOT_DIR, p_ui, ui_env, log_path=tmp_path / "ui.log") as ui_url,
            httpx.Client(base_url=ui_url, timeout=45.0, follow_redirects=True) as client,
        ):
            # Health check confirms all 3 backends reachable
            health = client.get("/health").json()
            assert health["backends"]["task1"]["ok"] is True
            assert health["backends"]["task2"]["ok"] is True
            assert health["backends"]["task3"]["ok"] is True

            # Task 1 UI query -> insufficient evidence -> resolve escalation
            q = client.post("/knowledge/query", data={"query": "How do I enable SAML SSO login?"})
            assert q.status_code == 200
            assert "Insufficient Evidence" in q.text
            esc_match = re.search(r'action="/knowledge/escalations/([^/]+)/resolve"', q.text)
            assert esc_match is not None
            esc_id = esc_match.group(1)

            res = client.post(
                f"/knowledge/escalations/{esc_id}/resolve",
                data={
                    "resolved_by": "consultant-lead",
                    "approved_answer": "Enable SAML SSO under Settings > Integrations > SSO.",
                    "resolution_notes": "Verified live.",
                    "verified_sources": "https://support.brilliantdirectories.com/support/sso",
                    "knowledge_scope": "global",
                    "publish_to_knowledge_base": "true",
                },
            )
            assert res.status_code == 200
            assert "published to retrieval" in res.text

            # Task 2 UI ingests custom SSO email and receives newly resolved Task 1 citation
            inbox = client.post(
                "/inbox/ingest",
                data={
                    "sender_email": "ops@acme.com",
                    "sender_name": "Alex",
                    "subject": "How do I enable SAML SSO login?",
                    "body": "Can you share instructions on how to enable SAML SSO login?",
                },
            )
            assert inbox.status_code == 200
            assert "https://support.brilliantdirectories.com/support/sso" in inbox.text

            # Task 3 UI builds Meeting A draft -> blocks unapproved release -> approves -> diffs Meeting C
            draft_a = client.post(
                "/scope/drafts",
                data={
                    "sample_filename": "meeting_a_website_improvements.txt",
                    "created_by": "lead-architect",
                },
            )
            assert draft_a.status_code == 200
            assert "Website Improvements" in draft_a.text
            ver_match = re.search(r'action="/scope/versions/([^/]+)/approve"', draft_a.text)
            assert ver_match is not None
            v1_id = ver_match.group(1)
            proj_id = v1_id.split("::")[0]

            blocked = client.post(
                f"/scope/versions/{v1_id}/release",
                data={"project_id": proj_id, "actor": "sales"},
            )
            assert blocked.status_code == 200
            assert "Release blocked:" in blocked.text

            approved = client.post(
                f"/scope/versions/{v1_id}/approve",
                data={"project_id": proj_id, "reviewer_id": "principal"},
            )
            assert approved.status_code == 200
            assert "Status: approved" in approved.text

            diff_c = client.post(
                f"/scope/projects/{proj_id}/followup-diff",
                data={"sample_filename": "meeting_c_website_followup.txt", "created_by": "lead-architect"},
            )
            ui_log = (tmp_path / "ui.log").read_text(encoding="utf-8", errors="replace")
            assert diff_c.status_code == 200, f"diff_c failed:\n{ui_log}"
            assert "Baseline Comparison Report" in diff_c.text
