"""Pure-Python FastAPI + Jinja2 Web UI for all three AI Tech Consultant workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ui.client import ApiResult, BackendGateway
from ui.config import UISettings, get_ui_settings

UI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = UI_DIR / "templates"
STATIC_DIR = UI_DIR / "static"


def get_gateway(cfg: UISettings = Depends(get_ui_settings)) -> BackendGateway:
    """FastAPI dependency returning the configured HTTP-only BackendGateway."""
    return BackendGateway(cfg)


def _flash_redirect(
    base_path: str,
    *,
    message: str,
    kind: str = "ok",
    extra_params: dict[str, str] | None = None,
) -> RedirectResponse:
    params = [f"flash={quote_plus(message)}", f"flash_kind={quote_plus(kind)}"]
    for key, value in (extra_params or {}).items():
        if value:
            params.append(f"{quote_plus(key)}={quote_plus(value)}")
    return RedirectResponse(url=f"{base_path}?{'&'.join(params)}", status_code=303)


def _request_id(request: Request) -> str:
    incoming = request.headers.get("X-Request-ID")
    return incoming.strip() if incoming and incoming.strip() else str(uuid4())


def _safe_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


async def _load_knowledge_context(
    gateway: BackendGateway,
    *,
    req_id: str,
    query_result: dict[str, Any] | None = None,
    query_text: str = "",
    top_k: int = 5,
    include_images: bool = True,
    flash: str | None = None,
    flash_kind: str = "info",
    task1_error: str | None = None,
) -> dict[str, Any]:
    health = await gateway.service_health_summary(request_id=req_id)
    ing_res = await gateway.request("task1", "GET", "/ingestion/status", params={"limit": 8}, request_id=req_id)
    esc_res = await gateway.request("task1", "GET", "/escalations", params={"limit": 25}, request_id=req_id)

    errors = [msg for msg in (task1_error,) if msg]
    for res in (ing_res, esc_res):
        if not res.ok and res.error_message and res.error_message not in errors:
            errors.append(res.error_message)

    return {
        "active_nav": "knowledge",
        "health": health,
        "flash": flash,
        "flash_kind": flash_kind,
        "backend_error": " | ".join(errors) if errors else None,
        "query_text": query_text,
        "top_k": top_k,
        "include_images": include_images,
        "query_result": query_result,
        "ingestion_status": ing_res.data if ing_res.ok else None,
        "escalations": (esc_res.data or {}).get("items", []) if esc_res.ok else [],
    }


async def _load_inbox_context(
    gateway: BackendGateway,
    *,
    req_id: str,
    selected_review_id: str | None = None,
    flash: str | None = None,
    flash_kind: str = "info",
    task2_error: str | None = None,
) -> dict[str, Any]:
    health = await gateway.service_health_summary(request_id=req_id)
    reviews_res = await gateway.request("task2", "GET", "/reviews", params={"limit": 50}, request_id=req_id)
    autonomy_res = await gateway.request("task2", "GET", "/autonomy/status", request_id=req_id)
    prompts_res = await gateway.request("task2", "GET", "/prompts/versions", request_id=req_id)
    outbound_res = await gateway.request("task2", "GET", "/outbound-logs", params={"limit": 15}, request_id=req_id)
    samples_res = await gateway.request("task2", "GET", "/dataset/samples", params={"limit": 8}, request_id=req_id)

    reviews: list[dict[str, Any]] = (reviews_res.data or {}).get("items", []) if reviews_res.ok else []
    selected_review: dict[str, Any] | None = None
    if selected_review_id:
        selected_review = next((r for r in reviews if r.get("review_id") == selected_review_id), None)
        if selected_review is None:
            single = await gateway.request("task2", "GET", f"/reviews/{selected_review_id}", request_id=req_id)
            if single.ok and isinstance(single.data, dict):
                selected_review = single.data
    if selected_review is None and reviews:
        selected_review = next((r for r in reviews if r.get("approval_outcome") == "pending"), reviews[0])

    errors = [msg for msg in (task2_error,) if msg]
    for res in (reviews_res, autonomy_res, prompts_res, outbound_res):
        if not res.ok and res.error_message and res.error_message not in errors:
            errors.append(res.error_message)

    return {
        "active_nav": "inbox",
        "health": health,
        "flash": flash,
        "flash_kind": flash_kind,
        "backend_error": " | ".join(errors) if errors else None,
        "reviews": reviews,
        "selected_review": selected_review,
        "autonomy": autonomy_res.data if autonomy_res.ok else None,
        "prompt_versions": prompts_res.data if prompts_res.ok and isinstance(prompts_res.data, list) else [],
        "outbound_logs": outbound_res.data if outbound_res.ok and isinstance(outbound_res.data, list) else [],
        "samples": samples_res.data if samples_res.ok and isinstance(samples_res.data, list) else [],
    }


async def _load_scope_context(
    gateway: BackendGateway,
    *,
    req_id: str,
    selected_project_id: str | None = None,
    selected_version_id: str | None = None,
    flash: str | None = None,
    flash_kind: str = "info",
    task3_error: str | None = None,
) -> dict[str, Any]:
    health = await gateway.service_health_summary(request_id=req_id)
    projects_res = await gateway.request("task3", "GET", "/projects", request_id=req_id)
    transcripts_res = await gateway.request("task3", "GET", "/transcripts", request_id=req_id)

    projects: list[dict[str, Any]] = (
        projects_res.data if projects_res.ok and isinstance(projects_res.data, list) else []
    )
    transcripts: list[dict[str, Any]] = (
        transcripts_res.data if transcripts_res.ok and isinstance(transcripts_res.data, list) else []
    )

    project_id = selected_project_id or (projects[0]["project_id"] if projects else None)
    history: dict[str, Any] | None = None
    selected_version: dict[str, Any] | None = None
    versions: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []

    errors = [msg for msg in (task3_error,) if msg]
    for res in (projects_res, transcripts_res):
        if not res.ok and res.error_message and res.error_message not in errors:
            errors.append(res.error_message)

    if project_id:
        hist_res = await gateway.request(
            "task3", "GET", f"/projects/{project_id}/versions", request_id=req_id
        )
        if hist_res.ok and isinstance(hist_res.data, dict):
            history = hist_res.data
            versions = list(history.get("versions", []))
            audit_events = list(history.get("audit_events", []))
            if selected_version_id:
                selected_version = next(
                    (v for v in versions if v.get("version_id") == selected_version_id),
                    None,
                )
            if selected_version is None and versions:
                selected_version = versions[-1]
        elif not hist_res.ok and hist_res.error_message:
            errors.append(hist_res.error_message)

    task1_unavailable_in_version = False
    if selected_version:
        feas = (selected_version.get("package") or {}).get("feasibility_report") or {}
        if feas.get("task1_reachable") is False:
            task1_unavailable_in_version = True

    return {
        "active_nav": "scope",
        "health": health,
        "flash": flash,
        "flash_kind": flash_kind,
        "backend_error": " | ".join(errors) if errors else None,
        "projects": projects,
        "transcripts": transcripts,
        "selected_project_id": project_id,
        "history": history,
        "versions": versions,
        "selected_version": selected_version,
        "audit_events": list(reversed(audit_events)),
        "task1_unavailable_in_version": task1_unavailable_in_version,
    }


def create_ui_app() -> FastAPI:
    """Create and configure the BusinessLabs Python Web UI FastAPI application."""
    application = FastAPI(
        title="BusinessLabs — AI Tech Consultant UI",
        version="0.1.0",
        description="Clean Python Web UI for Knowledge Brain, Inbox Agent, and Meeting-to-Scope.",
    )
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @application.get("/health", tags=["system"])
    async def health(
        request: Request,
        gateway: BackendGateway = Depends(get_gateway),
    ) -> dict[str, object]:
        backends = await gateway.service_health_summary(request_id=_request_id(request))
        return {
            "status": "ok",
            "service": "businesslabs-ui",
            "backends": backends,
        }

    @application.get("/", response_class=HTMLResponse, tags=["ui"])
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/knowledge", status_code=302)

    # -----------------------------------------------------------------------
    # Task 1: Knowledge Brain View
    # -----------------------------------------------------------------------

    @application.get("/knowledge", response_class=HTMLResponse, tags=["ui-knowledge"])
    async def knowledge_page(
        request: Request,
        flash: str | None = Query(default=None),
        flash_kind: str = Query(default="info"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> HTMLResponse:
        ctx = await _load_knowledge_context(
            gateway,
            req_id=_request_id(request),
            flash=flash,
            flash_kind=flash_kind,
        )
        return templates.TemplateResponse(request, "knowledge.html", ctx)

    @application.post("/knowledge/query", response_class=HTMLResponse, tags=["ui-knowledge"])
    async def submit_knowledge_query(
        request: Request,
        query: str = Form(default=""),
        top_k: int = Form(default=5),
        include_images: bool = Form(default=False),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> HTMLResponse:
        req_id = _request_id(request)
        cleaned = query.strip()
        if not cleaned:
            ctx = await _load_knowledge_context(
                gateway,
                req_id=req_id,
                query_text=query,
                top_k=top_k,
                include_images=include_images,
                flash="Please enter a product question before querying.",
                flash_kind="warn",
            )
            return templates.TemplateResponse(request, "knowledge.html", ctx)

        res: ApiResult = await gateway.request(
            "task1",
            "POST",
            "/query",
            json_body={
                "query": cleaned,
                "top_k": max(1, min(20, top_k)),
                "include_images": include_images,
            },
            request_id=req_id,
        )
        ctx = await _load_knowledge_context(
            gateway,
            req_id=req_id,
            query_result=res.data if res.ok and isinstance(res.data, dict) else None,
            query_text=cleaned,
            top_k=top_k,
            include_images=include_images,
            task1_error=res.error_message if not res.ok else None,
        )
        return templates.TemplateResponse(request, "knowledge.html", ctx)

    @application.post("/knowledge/escalations/create", tags=["ui-knowledge"])
    async def create_escalation_from_ui(
        request: Request,
        query: str = Form(...),
        reason: str = Form(...),
        priority: str = Form(default="medium"),
        requester_email: str = Form(default=""),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task1",
            "POST",
            "/escalations",
            json_body={
                "query": query.strip(),
                "reason": reason.strip(),
                "priority": priority,
                "requester_email": requester_email.strip() or None,
            },
            request_id=_request_id(request),
            idempotency_key=f"ui-esc-{uuid4()}",
        )
        if not res.ok:
            return _flash_redirect("/knowledge", message=res.error_message or "Escalation failed.", kind="danger")
        esc_id = (res.data or {}).get("escalation_id", "")
        return _flash_redirect("/knowledge", message=f"Escalation created ({esc_id}).", kind="ok")

    @application.post("/knowledge/escalations/{escalation_id}/resolve", tags=["ui-knowledge"])
    async def resolve_escalation_from_ui(
        request: Request,
        escalation_id: str,
        resolved_by: str = Form(...),
        approved_answer: str = Form(...),
        resolution_notes: str = Form(...),
        verified_sources: str = Form(default=""),
        knowledge_scope: str = Form(default="global"),
        publish_to_knowledge_base: bool = Form(default=False),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        sources_list = [
            item.strip()
            for item in verified_sources.replace("\r", "\n").replace(",", "\n").splitlines()
            if item.strip()
        ]
        res = await gateway.request(
            "task1",
            "POST",
            f"/escalations/{escalation_id}/resolve",
            json_body={
                "resolved_by": resolved_by.strip(),
                "approved_answer": approved_answer.strip(),
                "resolution_notes": resolution_notes.strip(),
                "verified_sources": sources_list,
                "knowledge_scope": knowledge_scope,
                "publish_to_knowledge_base": publish_to_knowledge_base,
            },
            request_id=_request_id(request),
            idempotency_key=f"ui-resolve-{escalation_id}-{uuid4()}",
        )
        if not res.ok:
            return _flash_redirect("/knowledge", message=res.error_message or "Failed to resolve escalation.", kind="danger")
        krec = (res.data or {}).get("knowledge_record_id")
        msg = (
            f"Escalation {escalation_id} resolved and published to retrieval ({krec})."
            if krec
            else f"Escalation {escalation_id} marked resolved."
        )
        return _flash_redirect("/knowledge", message=msg, kind="ok")

    @application.post("/knowledge/ingestion/run", tags=["ui-knowledge"])
    async def run_ingestion_from_ui(
        request: Request,
        source_label: str = Form(default="brilliant-directories-docs"),
        max_pages: int = Form(default=15),
        execute_sync: bool = Form(default=False),
        dry_run: bool = Form(default=False),
        enable_vision: bool = Form(default=False),
        full_refresh: bool = Form(default=False),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task1",
            "POST",
            "/ingestion/run",
            json_body={
                "source_label": source_label.strip() or "brilliant-directories-docs",
                "max_pages": max(1, min(200, max_pages)),
                "execute_sync": execute_sync,
                "dry_run": dry_run,
                "enable_vision": enable_vision,
                "full_refresh": full_refresh,
            },
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/knowledge", message=res.error_message or "Ingestion trigger failed.", kind="danger")
        data = res.data or {}
        return _flash_redirect(
            "/knowledge",
            message=f"{data.get('message', 'Ingestion submitted')} (run_id={data.get('run_id', '-')})",
            kind="ok",
        )

    @application.post("/knowledge/ingestion/{run_id}/rollback", tags=["ui-knowledge"])
    async def rollback_ingestion_from_ui(
        request: Request,
        run_id: str,
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task1",
            "POST",
            f"/ingestion/{run_id}/rollback",
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/knowledge", message=res.error_message or "Rollback failed.", kind="danger")
        return _flash_redirect("/knowledge", message=(res.data or {}).get("message", f"Rolled back {run_id}"), kind="ok")

    # -----------------------------------------------------------------------
    # Task 2: Inbox Review View
    # -----------------------------------------------------------------------

    @application.get("/inbox", response_class=HTMLResponse, tags=["ui-inbox"])
    async def inbox_page(
        request: Request,
        review_id: str | None = Query(default=None),
        flash: str | None = Query(default=None),
        flash_kind: str = Query(default="info"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> HTMLResponse:
        ctx = await _load_inbox_context(
            gateway,
            req_id=_request_id(request),
            selected_review_id=review_id,
            flash=flash,
            flash_kind=flash_kind,
        )
        return templates.TemplateResponse(request, "inbox.html", ctx)

    @application.post("/inbox/ingest", tags=["ui-inbox"])
    async def ingest_email_from_ui(
        request: Request,
        sample_id: str = Form(default=""),
        sender_email: str = Form(default=""),
        sender_name: str = Form(default=""),
        subject: str = Form(default=""),
        body: str = Form(default=""),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        req_id = _request_id(request)
        payload: dict[str, Any] | None = None

        if sample_id.strip():
            samples_res = await gateway.request(
                "task2", "GET", "/dataset/samples", params={"limit": 56}, request_id=req_id
            )
            if not samples_res.ok:
                return _flash_redirect("/inbox", message=samples_res.error_message or "Could not load sample.", kind="danger")
            match = next((s for s in (samples_res.data or []) if s.get("id") == sample_id.strip()), None)
            if match is None:
                return _flash_redirect("/inbox", message=f"Sample '{sample_id}' not found.", kind="warn")
            unique_email_id = f"{match['id']}-{uuid4().hex[:6]}"
            payload = {
                "id": unique_email_id,
                "sender_email": match["sender_email"],
                "sender_name": match.get("sender_name"),
                "account_id": match.get("account_id"),
                "thread_id": match.get("thread_id"),
                "subject": match["subject"],
                "body": match["body"],
            }
        else:
            if not sender_email.strip() or not subject.strip() or not body.strip():
                return _flash_redirect(
                    "/inbox",
                    message="Select a sample email or fill in sender email, subject, and body.",
                    kind="warn",
                )
            payload = {
                "id": f"ui-email-{uuid4().hex[:8]}",
                "sender_email": sender_email.strip(),
                "sender_name": sender_name.strip() or None,
                "subject": subject.strip(),
                "body": body.strip(),
            }

        res = await gateway.request(
            "task2",
            "POST",
            "/emails/ingest",
            json_body=payload,
            request_id=req_id,
            idempotency_key=f"ui-ingest-{payload['id']}",
        )
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Email ingest failed.", kind="danger")

        review = (res.data or {}).get("review") or {}
        rev_id = str(review.get("review_id", ""))
        kb_status = review.get("knowledge_brain_status", "")
        kind = "warn" if kb_status == "unavailable" else "ok"
        msg = (
            f"Ingested email {payload['id']} (Knowledge status: {kb_status})."
            if kb_status == "unavailable"
            else f"Email {payload['id']} classified as {review.get('predicted_category')}."
        )
        return _flash_redirect(
            "/inbox",
            message=msg,
            kind=kind,
            extra_params={"review_id": rev_id},
        )

    @application.post("/inbox/reviews/{review_id}/action", tags=["ui-inbox"])
    async def submit_review_action_from_ui(
        request: Request,
        review_id: str,
        action: str = Form(...),
        reviewer_id: str = Form(default="consultant@businesslabs.local"),
        edited_reply: str = Form(default=""),
        correction_reason: str = Form(default=""),
        correction_notes: str = Form(default=""),
        forward_to_task1: bool = Form(default=False),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task2",
            "POST",
            f"/reviews/{review_id}/action",
            json_body={
                "action": action,
                "reviewer_id": reviewer_id.strip() or "consultant@businesslabs.local",
                "edited_reply": edited_reply.strip() or None,
                "correction_reason": correction_reason.strip() or None,
                "correction_notes": correction_notes.strip() or None,
                "forward_to_task1": forward_to_task1,
                "idempotency_key": f"ui-act-{review_id}-{uuid4().hex[:8]}",
            },
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect(
                "/inbox",
                message=res.error_message or "Review action blocked.",
                kind="danger",
                extra_params={"review_id": review_id},
            )
        updated = (res.data or {}).get("review") or {}
        return _flash_redirect(
            "/inbox",
            message=f"Review {review_id} recorded outcome '{updated.get('approval_outcome')}'.",
            kind="ok",
            extra_params={"review_id": review_id},
        )

    @application.post("/inbox/autonomy/{category}/toggle", tags=["ui-inbox"])
    async def toggle_autonomy_from_ui(
        request: Request,
        category: str,
        enabled: bool = Form(...),
        actor: str = Form(default="ui-reviewer"),
        reason: str = Form(default="Toggled via Inbox UI"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task2",
            "POST",
            f"/autonomy/{category}/toggle",
            json_body={"enabled": enabled, "actor": actor, "reason": reason},
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Autonomy toggle rejected.", kind="danger")
        state = "enabled" if enabled else "disabled"
        return _flash_redirect("/inbox", message=f"Autonomy for '{category}' {state}.", kind="ok")

    @application.post("/inbox/prompts/candidate", tags=["ui-inbox"])
    async def create_prompt_candidate_from_ui(
        request: Request,
        created_by: str = Form(default="ui-reviewer"),
        min_occurrences: int = Form(default=1),
        notes: str = Form(default="Synthesized from UI human review edits"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task2",
            "POST",
            "/prompts/candidate",
            json_body={
                "created_by": created_by,
                "min_occurrences": max(1, min_occurrences),
                "notes": notes.strip() or None,
            },
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Could not create prompt candidate.", kind="danger")
        ver = (res.data or {}).get("version_number", "?")
        return _flash_redirect("/inbox", message=f"Created candidate prompt version v{ver}.", kind="ok")

    @application.post("/inbox/prompts/{version_id}/evaluate", tags=["ui-inbox"])
    async def evaluate_prompt_from_ui(
        request: Request,
        version_id: str,
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request("task2", "POST", f"/prompts/{version_id}/evaluate", request_id=_request_id(request))
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Evaluation failed.", kind="danger")
        score = (res.data or {}).get("eval_score")
        return _flash_redirect("/inbox", message=f"Evaluated prompt {version_id}: eval_score={score}.", kind="ok")

    @application.post("/inbox/prompts/{version_id}/promote", tags=["ui-inbox"])
    async def promote_prompt_from_ui(
        request: Request,
        version_id: str,
        actor: str = Form(default="ui-reviewer"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task2",
            "POST",
            f"/prompts/{version_id}/promote",
            json_body={"actor": actor, "min_eval_score": 0.85},
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Promotion rejected.", kind="danger")
        return _flash_redirect("/inbox", message=f"Promoted prompt {version_id} to active.", kind="ok")

    @application.post("/inbox/prompts/rollback", tags=["ui-inbox"])
    async def rollback_prompt_from_ui(
        request: Request,
        actor: str = Form(default="ui-reviewer"),
        reason: str = Form(default="Rolled back via UI"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task2",
            "POST",
            "/prompts/rollback",
            json_body={"actor": actor, "reason": reason},
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect("/inbox", message=res.error_message or "Prompt rollback failed.", kind="danger")
        ver = (res.data or {}).get("version_number", "?")
        return _flash_redirect("/inbox", message=f"Rolled back active prompt to v{ver}.", kind="ok")

    # -----------------------------------------------------------------------
    # Task 3: Scope & Proposal Builder View
    # -----------------------------------------------------------------------

    @application.get("/scope", response_class=HTMLResponse, tags=["ui-scope"])
    async def scope_page(
        request: Request,
        project_id: str | None = Query(default=None),
        version_id: str | None = Query(default=None),
        flash: str | None = Query(default=None),
        flash_kind: str = Query(default="info"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> HTMLResponse:
        ctx = await _load_scope_context(
            gateway,
            req_id=_request_id(request),
            selected_project_id=project_id,
            selected_version_id=version_id,
            flash=flash,
            flash_kind=flash_kind,
        )
        return templates.TemplateResponse(request, "scope.html", ctx)

    @application.post("/scope/drafts", tags=["ui-scope"])
    async def create_scope_draft_from_ui(
        request: Request,
        sample_filename: str = Form(default=""),
        transcript_text: str = Form(default=""),
        transcript_file: UploadFile | None = File(default=None),
        created_by: str = Form(default="consultant@businesslabs.local"),
        hourly_rate: str = Form(default=""),
        currency: str = Form(default=""),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        req_id = _request_id(request)
        texts: list[str] = []
        samples: list[str] = []

        if transcript_file is not None and transcript_file.filename:
            raw_bytes = await transcript_file.read()
            decoded = raw_bytes.decode("utf-8", errors="replace").strip()
            if decoded:
                texts.append(decoded)
        if transcript_text.strip():
            texts.append(transcript_text.strip())
        if not texts and sample_filename.strip():
            samples.append(sample_filename.strip())

        if not texts and not samples:
            return _flash_redirect(
                "/scope",
                message="Select a transcript fixture, upload a .txt file, or paste transcript text.",
                kind="warn",
            )

        body: dict[str, Any] = {
            "created_by": created_by.strip() or "consultant@businesslabs.local",
            "transcript_texts": texts,
            "sample_filenames": samples,
        }
        rate_val = _safe_float(hourly_rate)
        if rate_val is not None and rate_val > 0:
            body["hourly_rate"] = rate_val
        if currency.strip():
            body["currency"] = currency.strip()

        res = await gateway.request(
            "task3",
            "POST",
            "/projects/drafts",
            json_body=body,
            request_id=req_id,
            idempotency_key=f"ui-draft-{uuid4()}",
        )
        if not res.ok:
            return _flash_redirect("/scope", message=res.error_message or "Draft generation failed.", kind="danger")

        ver = res.data or {}
        return _flash_redirect(
            "/scope",
            message=f"Generated unapproved draft v{ver.get('version_number')} for project '{ver.get('project_id')}'.",
            kind="ok",
            extra_params={
                "project_id": str(ver.get("project_id", "")),
                "version_id": str(ver.get("version_id", "")),
            },
        )

    @application.post("/scope/projects/{project_id}/followup-diff", tags=["ui-scope"])
    async def create_followup_diff_from_ui(
        request: Request,
        project_id: str,
        sample_filename: str = Form(default=""),
        transcript_text: str = Form(default=""),
        transcript_file: UploadFile | None = File(default=None),
        created_by: str = Form(default="consultant@businesslabs.local"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        texts: list[str] = []
        samples: list[str] = []

        if transcript_file is not None and transcript_file.filename:
            raw_bytes = await transcript_file.read()
            decoded = raw_bytes.decode("utf-8", errors="replace").strip()
            if decoded:
                texts.append(decoded)
        if transcript_text.strip():
            texts.append(transcript_text.strip())
        if not texts and sample_filename.strip():
            samples.append(sample_filename.strip())

        if not texts and not samples:
            return _flash_redirect(
                "/scope",
                message="Select or upload a follow-up transcript (e.g. meeting_c_website_followup.txt).",
                kind="warn",
                extra_params={"project_id": project_id},
            )

        res = await gateway.request(
            "task3",
            "POST",
            f"/projects/{project_id}/followup-diff",
            json_body={
                "created_by": created_by.strip() or "consultant@businesslabs.local",
                "transcript_texts": texts,
                "sample_filenames": samples,
            },
            request_id=_request_id(request),
            idempotency_key=f"ui-diff-{project_id}-{uuid4()}",
        )
        if not res.ok:
            return _flash_redirect(
                "/scope",
                message=res.error_message or "Follow-up baseline diff failed.",
                kind="danger",
                extra_params={"project_id": project_id},
            )
        ver = res.data or {}
        return _flash_redirect(
            "/scope",
            message=f"Generated follow-up diff draft v{ver.get('version_number')} against approved baseline.",
            kind="ok",
            extra_params={
                "project_id": project_id,
                "version_id": str(ver.get("version_id", "")),
            },
        )

    @application.post("/scope/versions/{version_id}/approve", tags=["ui-scope"])
    async def approve_scope_version_from_ui(
        request: Request,
        version_id: str,
        project_id: str = Form(default=""),
        reviewer_id: str = Form(default="principal-consultant"),
        review_notes: str = Form(default=""),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task3",
            "POST",
            f"/versions/{version_id}/approve",
            json_body={
                "reviewer_id": reviewer_id.strip() or "principal-consultant",
                "review_notes": review_notes.strip() or None,
            },
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect(
                "/scope",
                message=res.error_message or "Approval failed.",
                kind="danger",
                extra_params={"project_id": project_id, "version_id": version_id},
            )
        return _flash_redirect(
            "/scope",
            message=f"Approved {version_id} as active baseline.",
            kind="ok",
            extra_params={"project_id": project_id, "version_id": version_id},
        )

    @application.post("/scope/versions/{version_id}/reject", tags=["ui-scope"])
    async def reject_scope_version_from_ui(
        request: Request,
        version_id: str,
        project_id: str = Form(default=""),
        reviewer_id: str = Form(default="principal-consultant"),
        review_notes: str = Form(default=""),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task3",
            "POST",
            f"/versions/{version_id}/reject",
            json_body={
                "reviewer_id": reviewer_id.strip() or "principal-consultant",
                "review_notes": review_notes.strip() or None,
            },
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect(
                "/scope",
                message=res.error_message or "Rejection failed.",
                kind="danger",
                extra_params={"project_id": project_id, "version_id": version_id},
            )
        return _flash_redirect(
            "/scope",
            message=f"Rejected {version_id}. Prior approved baseline remains active.",
            kind="warn",
            extra_params={"project_id": project_id, "version_id": version_id},
        )

    @application.post("/scope/versions/{version_id}/release", tags=["ui-scope"])
    async def release_scope_version_from_ui(
        request: Request,
        version_id: str,
        project_id: str = Form(default=""),
        actor: str = Form(default="account-lead"),
        gateway: BackendGateway = Depends(get_gateway),
    ) -> RedirectResponse:
        res = await gateway.request(
            "task3",
            "POST",
            f"/versions/{version_id}/release",
            json_body={"actor": actor.strip() or "account-lead"},
            request_id=_request_id(request),
        )
        if not res.ok:
            return _flash_redirect(
                "/scope",
                message=f"Release blocked: {res.error_message or 'Human approval required.'}",
                kind="danger",
                extra_params={"project_id": project_id, "version_id": version_id},
            )
        return _flash_redirect(
            "/scope",
            message=f"Released approved version {version_id} to client.",
            kind="ok",
            extra_params={"project_id": project_id, "version_id": version_id},
        )

    return application


app = create_ui_app()
