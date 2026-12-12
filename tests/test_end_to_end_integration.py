"""End-to-end HTTP integration tests across Task 1, Task 2, and Task 3.

Runs Task 1, Task 2, and Task 3 in separate uvicorn subprocesses on ephemeral
localhost ports so:
1. Package namespace isolation is respected (Task 1 and Task 3 both define ``app``).
2. Cross-task HTTP wiring, ``X-Request-ID`` propagation, idempotency keys, retries,
   and dependency failure handling are verified over real TCP sockets.
"""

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

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


@contextmanager
def _mock_anthropic_server() -> Iterator[str]:
    """Local offline Anthropic Messages API stub supporting grounded chunk citations."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/messages":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)
            user_prompt = ""
            for msg in payload.get("messages", []):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        user_prompt = content
                    elif isinstance(content, list):
                        user_prompt = "\n".join(
                            part.get("text", "") for part in content if isinstance(part, dict)
                        )

            chunk_matches = re.findall(
                r'<chunk\s+id="([^"]+)"[^>]*>(.*?)</chunk>',
                user_prompt,
                flags=re.DOTALL,
            )
            if chunk_matches:
                top_id, top_body = chunk_matches[0]
                snippet = " ".join(top_body.strip().split())[:280]
                structured = {
                    "answer": f"Based on verified documentation: {snippet}",
                    "sufficient_evidence": True,
                    "insufficiency_reason": None,
                    "cited_chunk_ids": [top_id],
                    "confidence": 0.92,
                }
            else:
                structured = {
                    "answer": "Insufficient evidence in retrieved documentation to answer reliably.",
                    "sufficient_evidence": False,
                    "insufficiency_reason": "no_relevant_evidence",
                    "cited_chunk_ids": [],
                    "confidence": 0.1,
                }

            response_body = json.dumps(
                {
                    "id": "msg_e2e_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": payload.get("model", "claude-sonnet-4-20250514"),
                    "content": [{"type": "text", "text": json.dumps(structured)}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 100, "output_tokens": 80},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def _wait_ready(
    url: str,
    proc: subprocess.Popen[str],
    log_file: tempfile._TemporaryFileWrapper[str] | object,
    timeout_s: float = 20.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                try:
                    log_file.seek(0)  # type: ignore[union-attr]
                    output_text = log_file.read()  # type: ignore[union-attr]
                except OSError:
                    output_text = ""
                raise RuntimeError(
                    f"Service {url} exited early ({proc.returncode}):\n{output_text}"
                )
            try:
                resp = client.get(f"{url}/health")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
    raise TimeoutError(f"Service did not become healthy at {url}/health within {timeout_s}s")


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


@contextmanager
def _start_service(
    *,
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
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            _wait_ready(base_url, proc, log_file)
            yield base_url
        finally:
            _stop_proc(proc)


def _sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


def test_cross_task_end_to_end_http_flow(tmp_path: Path) -> None:
    """Verify full cross-task HTTP integration, knowledge updates, diffs, and request correlation."""
    t1_port = _find_free_port()
    t2_port = _find_free_port()
    t3_port = _find_free_port()
    t1_url = f"http://127.0.0.1:{t1_port}"

    with _mock_anthropic_server() as mock_claude_url:
        base_env = os.environ.copy()
        base_env["APP_ENV"] = "test"
        base_env["LOG_LEVEL"] = "WARNING"

        t1_env = base_env.copy()
        t1_env.update(
            {
                "ANTHROPIC_API_KEY": "test-integration-key",
                "ANTHROPIC_BASE_URL": mock_claude_url,
                "EMBEDDING_PROVIDER": "local-hashing",
                "EMBEDDING_DIMENSION": "384",
                "VECTOR_STORE_BACKEND": "chroma",
                "VECTOR_STORE_PATH": str(tmp_path / "chroma"),
                "RETRIEVAL_MIN_RELEVANCE_SCORE": "0.05",
                "DATABASE_URL": _sqlite_url(tmp_path / "task1.db"),
                "IMAGE_CACHE_DIR": str(tmp_path / "images"),
                "EVAL_CASES_PATH": str(tmp_path / "t1_eval.jsonl"),
            }
        )

        # Leave ANTHROPIC_API_KEY unset on Task 2 & Task 3 so they use deterministic fallback logic
        # while querying Task 1 strictly over HTTP.
        t2_env = base_env.copy()
        t2_env.update(
            {
                "ANTHROPIC_API_KEY": "",
                "TASK1_BASE_URL": t1_url,
                "TASK1_TIMEOUT_SECONDS": "10.0",
                "TASK1_MAX_RETRIES": "2",
                "TASK2_DATABASE_URL": _sqlite_url(tmp_path / "task2.db"),
            }
        )

        t3_env = base_env.copy()
        t3_env.update(
            {
                "ANTHROPIC_API_KEY": "",
                "TASK1_BASE_URL": t1_url,
                "TASK1_TIMEOUT_SECONDS": "10.0",
                "TASK1_MAX_RETRIES": "2",
                "TASK3_DATABASE_URL": _sqlite_url(tmp_path / "task3.db"),
            }
        )

        with (
            _start_service(
                app_target="app.main:app",
                app_dir=ROOT_DIR / "task1-knowledge-brain",
                port=t1_port,
                env=t1_env,
            ) as task1_base,
            _start_service(
                app_target="inbox_agent.app:app",
                app_dir=ROOT_DIR / "task2-inbox-agent",
                port=t2_port,
                env=t2_env,
            ) as task2_base,
            _start_service(
                app_target="app.api:app",
                app_dir=ROOT_DIR / "task3-meeting-to-scope",
                port=t3_port,
                env=t3_env,
                log_path=tmp_path / "task3_server.log",
            ) as task3_base,
            httpx.Client(timeout=60.0) as client,
        ):
            # 1. Health checks + X-Request-ID echo across all 3 services
            h1 = client.get(f"{task1_base}/health", headers={"X-Request-ID": "e2e-health-1"})
            h2 = client.get(f"{task2_base}/health", headers={"X-Request-ID": "e2e-health-2"})
            h3 = client.get(f"{task3_base}/health", headers={"X-Request-ID": "e2e-health-3"})
            assert h1.status_code == 200 and h1.headers["X-Request-ID"] == "e2e-health-1"
            assert h2.status_code == 200 and h2.headers["X-Request-ID"] == "e2e-health-2"
            assert h2.json()["task1_knowledge_brain"]["reachable"] is True
            assert h3.status_code == 200 and h3.headers["X-Request-ID"] == "e2e-health-3"

            # 2. Task 1 missing-knowledge abstention -> escalation -> idempotent resolution
            q_gap = client.post(
                f"{task1_base}/query",
                headers={"X-Request-ID": "e2e-req-gap-1"},
                json={"query": "How do I configure Single Sign-On SAML member authentication?"},
            )
            assert q_gap.status_code == 200
            gap_body = q_gap.json()
            assert gap_body["insufficient_evidence"] is True
            assert gap_body["needs_human"] is True
            assert gap_body["escalation"]["recommended"] is True
            esc_id = gap_body["escalation"]["escalation_id"]
            assert esc_id

            resolve_payload = {
                "resolved_by": "senior-consultant",
                "resolution_notes": (
                    "Verified SSO SAML setup path under Settings > Integrations > SSO & SAML."
                ),
                "approved_answer": (
                    "To configure Single Sign-On SAML member authentication, go to "
                    "Settings > Integrations > SSO & SAML, enter your IdP Entity ID, SSO URL, "
                    "and X.509 certificate, then enable SAML Login."
                ),
                "verified_sources": ["https://support.brilliantdirectories.com/support/sso-saml"],
                "knowledge_scope": "global",
                "publish_to_knowledge_base": True,
            }
            res1 = client.post(
                f"{task1_base}/escalations/{esc_id}/resolve",
                headers={
                    "X-Request-ID": "e2e-req-resolve-1",
                    "Idempotency-Key": "idem-resolve-sso-1",
                },
                json=resolve_payload,
            )
            assert res1.status_code == 200
            res1_body = res1.json()
            assert res1_body["status"] == "resolved"
            assert res1_body["knowledge_record_id"]

            # Replay with identical Idempotency-Key must return the exact same knowledge record
            res2 = client.post(
                f"{task1_base}/escalations/{esc_id}/resolve",
                headers={
                    "X-Request-ID": "e2e-req-resolve-retry",
                    "Idempotency-Key": "idem-resolve-sso-1",
                },
                json=resolve_payload,
            )
            assert res2.status_code == 200
            assert res2.json()["knowledge_record_id"] == res1_body["knowledge_record_id"]

            # 3. Task 2 ingests a related customer email and retrieves the newly published Task 1 answer
            ingest_resp = client.post(
                f"{task2_base}/emails/ingest",
                headers={
                    "X-Request-ID": "e2e-req-inbox-1",
                    "Idempotency-Key": "idem-email-sso-1",
                },
                json={
                    "id": "e2e-email-sso-001",
                    "sender_email": "ops@customer-example.com",
                    "sender_name": "Alex Customer",
                    "subject": "How do I configure Single Sign-On SAML authentication?",
                    "body": (
                        "Hi team, could you explain how to configure Single Sign-On SAML "
                        "member authentication in the admin dashboard?"
                    ),
                },
            )
            assert ingest_resp.status_code == 201
            ingest_body = ingest_resp.json()
            review = ingest_body["review"]
            assert review["knowledge_brain_status"] == "grounded"
            assert len(review["sources"]) >= 1
            assert any(
                "sso-saml" in (src.get("source_url") or "") for src in review["sources"]
            )

            # Approve & simulate outbound send, then assert duplicate finalized approval is blocked
            review_id = review["review_id"]
            approve_resp = client.post(
                f"{task2_base}/reviews/{review_id}/action",
                headers={"X-Request-ID": "e2e-req-inbox-approve"},
                json={
                    "action": "approve_as_is",
                    "reviewer_id": "reviewer-lead",
                    "idempotency_key": "idem-send-sso-1",
                },
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["review"]["approval_outcome"] == "approved_as_is"

            dup_resp = client.post(
                f"{task2_base}/reviews/{review_id}/action",
                json={
                    "action": "approve_as_is",
                    "reviewer_id": "reviewer-lead",
                    "idempotency_key": "idem-send-sso-2",
                },
            )
            assert dup_resp.status_code == 409

            outbound_resp = client.get(f"{task2_base}/outbound-logs")
            assert outbound_resp.status_code == 200
            assert any(item["email_id"] == "e2e-email-sso-001" for item in outbound_resp.json())

            # Verify Task 2 -> Task 1 X-Request-ID propagation in audit logs
            t2_audit = client.get(f"{task2_base}/audit-logs").json()
            assert any(
                (entry.get("details") or {}).get("request_id") == "e2e-req-inbox-1"
                for entry in t2_audit
            )
            t1_audit_after_t2 = client.get(f"{task1_base}/audit-logs").json()
            assert any(entry.get("request_id") == "e2e-req-inbox-1" for entry in t1_audit_after_t2)

            # 4. Task 3 Meeting A -> Task 1 HTTP feasibility -> Approve baseline -> Meeting C diff -> Gate
            draft_a = client.post(
                f"{task3_base}/projects/drafts",
                headers={
                    "X-Request-ID": "e2e-req-scope-a",
                    "Idempotency-Key": "idem-draft-a-1",
                },
                json={
                    "sample_filenames": ["meeting_a_website_improvements.txt"],
                    "created_by": "lead-architect",
                },
            )
            assert draft_a.status_code == 201
            v1 = draft_a.json()
            project_id = v1["project_id"]
            v1_id = v1["version_id"]
            assert v1["status"] == "draft"
            assert v1["version_number"] == 1
            feasibility_items = v1["package"]["feasibility_report"]["items"]
            assert len(feasibility_items) >= 1

            # Idempotent retry on POST /projects/drafts returns identical v1
            draft_a_retry = client.post(
                f"{task3_base}/projects/drafts",
                headers={
                    "X-Request-ID": "e2e-req-scope-a-retry",
                    "Idempotency-Key": "idem-draft-a-1",
                },
                json={
                    "sample_filenames": ["meeting_a_website_improvements.txt"],
                    "created_by": "lead-architect",
                },
            )
            assert draft_a_retry.status_code == 201
            assert draft_a_retry.json()["version_id"] == v1_id

            # Verify Task 3 -> Task 1 X-Request-ID reached Task 1 audit logs
            t1_audit_after_t3 = client.get(f"{task1_base}/audit-logs").json()
            assert any(entry.get("request_id") == "e2e-req-scope-a" for entry in t1_audit_after_t3)

            # Releasing an unapproved draft must be blocked with 403
            blocked_v1 = client.post(
                f"{task3_base}/versions/{v1_id}/release",
                json={"actor": "account-exec"},
            )
            assert blocked_v1.status_code == 403

            # Approve Meeting A baseline
            approve_v1 = client.post(
                f"{task3_base}/versions/{v1_id}/approve",
                json={"reviewer_id": "principal-consultant", "review_notes": "Baseline approved."},
            )
            assert approve_v1.status_code == 200
            assert approve_v1.json()["status"] == "approved"

            # Meeting C follow-up baseline diff against approved v1
            diff_c = client.post(
                f"{task3_base}/projects/{project_id}/followup-diff",
                headers={
                    "X-Request-ID": "e2e-req-scope-c",
                    "Idempotency-Key": "idem-diff-c-1",
                },
                json={
                    "sample_filenames": ["meeting_c_website_followup.txt"],
                    "created_by": "lead-architect",
                },
            )
            diff_log = (tmp_path / "task3_server.log").read_text(encoding="utf-8", errors="replace")
            assert diff_c.status_code == 201, f"diff_c failed: {diff_c.text}\n{diff_log}"
            v2 = diff_c.json()
            v2_id = v2["version_id"]
            assert v2["status"] == "draft"
            assert v2["version_number"] == 2
            assert v2["change_report"] is not None
            assert v2["change_report"]["counts_by_category"].get("added", 0) >= 1

            # Block release of unapproved v2, then approve & release
            blocked_v2 = client.post(
                f"{task3_base}/versions/{v2_id}/release",
                json={"actor": "account-exec"},
            )
            assert blocked_v2.status_code == 403

            approve_v2 = client.post(
                f"{task3_base}/versions/{v2_id}/approve",
                json={"reviewer_id": "principal-consultant", "review_notes": "Follow-up approved."},
            )
            assert approve_v2.status_code == 200

            release_v2 = client.post(
                f"{task3_base}/versions/{v2_id}/release",
                json={"actor": "account-exec"},
            )
            assert release_v2.status_code == 200
            assert release_v2.json()["released_to_client"] is True

            history = client.get(f"{task3_base}/projects/{project_id}/versions")
            assert history.status_code == 200
            history_body = history.json()
            assert len(history_body["versions"]) == 2
            assert any(
                (evt.get("details") or {}).get("request_id") == "e2e-req-scope-c"
                for evt in history_body["audit_events"]
            )


def test_task1_unavailable_fault_injection(tmp_path: Path) -> None:
    """Verify Task 2 and Task 3 surface explicit failure states when Task 1 is unreachable."""
    unreachable_port = _find_free_port()
    dead_task1_url = f"http://127.0.0.1:{unreachable_port}"
    t2_port = _find_free_port()
    t3_port = _find_free_port()

    base_env = os.environ.copy()
    base_env["APP_ENV"] = "test"
    base_env["LOG_LEVEL"] = "WARNING"
    base_env["ANTHROPIC_API_KEY"] = ""

    t2_env = base_env.copy()
    t2_env.update(
        {
            "TASK1_BASE_URL": dead_task1_url,
            "TASK1_TIMEOUT_SECONDS": "1.0",
            "TASK1_MAX_RETRIES": "1",
            "TASK2_DATABASE_URL": _sqlite_url(tmp_path / "t2_fault.db"),
        }
    )

    t3_env = base_env.copy()
    t3_env.update(
        {
            "TASK1_BASE_URL": dead_task1_url,
            "TASK1_TIMEOUT_SECONDS": "1.0",
            "TASK1_MAX_RETRIES": "1",
            "TASK3_DATABASE_URL": _sqlite_url(tmp_path / "t3_fault.db"),
        }
    )

    with (
        _start_service(
            app_target="inbox_agent.app:app",
            app_dir=ROOT_DIR / "task2-inbox-agent",
            port=t2_port,
            env=t2_env,
        ) as task2_base,
        _start_service(
            app_target="app.api:app",
            app_dir=ROOT_DIR / "task3-meeting-to-scope",
            port=t3_port,
            env=t3_env,
        ) as task3_base,
        httpx.Client(timeout=20.0) as client,
    ):
        # Task 2 health shows task1 unreachable while Task 2 remains inspectable
        health = client.get(f"{task2_base}/health").json()
        assert health["task1_knowledge_brain"]["reachable"] is False

        # Task 2 must surface knowledge unavailability cleanly and refuse auto-approval
        ingest_resp = client.post(
            f"{task2_base}/emails/ingest",
            headers={"X-Request-ID": "fault-req-t2"},
            json={
                "id": "fault-email-001",
                "sender_email": "user@example.com",
                "subject": "How do I configure custom member search filters?",
                "body": "Please walk me through setting up custom member search filters.",
            },
        )
        assert ingest_resp.status_code == 201
        review = ingest_resp.json()["review"]
        assert review["knowledge_brain_status"] == "unavailable"
        assert review["sources"] == []
        assert "knowledge_brain_unavailable" in review["guardrail_flags"]
        assert "Knowledge Brain unavailable" in review["next_action_or_followup"]

        blocked_approve = client.post(
            f"{task2_base}/reviews/{review['review_id']}/action",
            json={"action": "approve_as_is", "reviewer_id": "reviewer-1"},
        )
        assert blocked_approve.status_code == 409

        # Task 3 must mark all feasibility items needs_clarification without inventing capabilities
        draft_resp = client.post(
            f"{task3_base}/projects/drafts",
            headers={"X-Request-ID": "fault-req-t3"},
            json={
                "sample_filenames": ["meeting_a_website_improvements.txt"],
                "created_by": "lead-architect",
            },
        )
        assert draft_resp.status_code == 201
        v1 = draft_resp.json()
        feasibility_items = v1["package"]["feasibility_report"]["items"]
        assert len(feasibility_items) >= 1
        assert all(f["classification"] == "needs_clarification" for f in feasibility_items)
        assert all(f["requires_expert_verification"] is True for f in feasibility_items)
        assert any(
            "Knowledge service unavailable"
            in " ".join(
                f.get("limitations_noted", [])
                + [f.get("rationale", ""), f.get("error_detail") or ""]
            )
            for f in feasibility_items
        )
