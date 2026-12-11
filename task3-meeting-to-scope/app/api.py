"""Pure-Python FastAPI application for Task 3 follow-up diffing, approval gate, and history."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from agents.pipeline import TranscriptToScopePipeline
from app.approval import (
    InvalidVersionStateError,
    NoApprovedBaselineError,
    ScopeApprovalService,
    UnapprovedReleaseBlockedError,
    VersionNotFoundError,
)
from app.config import MeetingScopeSettings, get_settings
from app.database import check_task3_db_health, get_task3_db, init_task3_db
from app.models import ScopeVersionRecord
from app.observability import RequestCorrelationMiddleware
from app.schemas import (
    PricingConfig,
    ReleaseProposalRequest,
    ScopeVersionHistoryResponse,
    ScopeVersionResponse,
    TranscriptDocument,
    TranscriptInputRequest,
    VersionReviewActionRequest,
)
from transcripts.loader import TRANSCRIPTS_DIR, load_transcript_file, parse_transcript_text


def get_scope_pipeline(
    cfg: MeetingScopeSettings = Depends(get_settings),
) -> TranscriptToScopePipeline:
    """FastAPI dependency returning the configured TranscriptToScopePipeline."""
    use_claude = bool(
        cfg.anthropic_api_key and cfg.anthropic_api_key != "your_anthropic_api_key_here"
    )
    return TranscriptToScopePipeline.from_settings(cfg, use_claude=use_claude)


def _load_docs_from_request(payload: TranscriptInputRequest) -> list[TranscriptDocument]:
    docs: list[TranscriptDocument] = []
    for idx, raw in enumerate(payload.transcript_texts):
        docs.append(parse_transcript_text(raw, source_name=f"inline-{idx}"))
    for fname in payload.sample_filenames:
        docs.append(load_transcript_file(TRANSCRIPTS_DIR / fname))
    if not docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide at least one transcript_texts or sample_filenames entry.",
        )
    return docs


def _resolve_pricing(
    payload: TranscriptInputRequest,
    cfg: MeetingScopeSettings,
) -> PricingConfig:
    return PricingConfig(
        hourly_rate=payload.hourly_rate or cfg.proposal_hourly_rate,
        currency=payload.currency or cfg.proposal_currency,
        tax_rate_percent=(
            payload.tax_rate_percent
            if payload.tax_rate_percent is not None
            else cfg.proposal_tax_rate_percent
        ),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize Task 3 SQLite tables on startup."""
    init_task3_db()
    yield


def create_task3_app() -> FastAPI:
    """Create and configure the Task 3 FastAPI application."""
    application = FastAPI(
        title="Task 3 — Meeting-to-Scope Approval & Diff API",
        version="0.1.0",
        description=(
            "Follow-up baseline diffing, human approval gate, and immutable "
            "version audit history for Meeting-to-Scope."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(RequestCorrelationMiddleware)

    @application.get("/health", tags=["system"])
    async def health(db: Session = Depends(get_task3_db)) -> dict[str, object]:
        db_ok, dialect, detail = check_task3_db_health(db)
        return {
            "status": "ok" if db_ok else "degraded",
            "service": "task3-meeting-to-scope",
            "database": {
                "status": "ok" if db_ok else "degraded",
                "dialect": dialect,
                "detail": detail,
            },
        }

    @application.get("/transcripts", tags=["transcripts"])
    async def list_sample_transcripts() -> list[dict[str, object]]:
        """Return built-in meeting transcript fixtures available for scoping."""
        items: list[dict[str, object]] = []
        for path in sorted(TRANSCRIPTS_DIR.glob("meeting_*.txt")):
            doc = load_transcript_file(path)
            items.append(
                {
                    "filename": path.name,
                    "meeting_id": doc.meeting_id,
                    "project_id": doc.project_id,
                    "title": doc.title,
                    "meeting_date": doc.meeting_date,
                    "parent_meeting_id": doc.parent_meeting_id,
                    "turn_count": len(doc.turns),
                }
            )
        return items

    @application.get("/projects", tags=["scope-versions"])
    async def list_projects(db: Session = Depends(get_task3_db)) -> list[dict[str, object]]:
        """List persisted Task 3 projects with latest and approved baseline status."""
        rows = list(
            db.scalars(
                select(ScopeVersionRecord).order_by(desc(ScopeVersionRecord.version_number))
            )
        )
        grouped: dict[str, list[ScopeVersionRecord]] = {}
        for row in rows:
            grouped.setdefault(row.project_id, []).append(row)

        summaries: list[dict[str, object]] = []
        for project_id, versions in grouped.items():
            latest = versions[0]
            approved = next((v for v in versions if v.status == "approved"), None)
            title = (latest.package_json or {}).get("project_view", {}).get("project_title", project_id)
            summaries.append(
                {
                    "project_id": project_id,
                    "project_title": title,
                    "version_count": len(versions),
                    "latest_version_id": latest.version_id,
                    "latest_version_number": latest.version_number,
                    "latest_status": latest.status,
                    "approved_version_id": approved.version_id if approved else None,
                    "approved_version_number": approved.version_number if approved else None,
                    "released_to_client": latest.released_to_client,
                    "updated_at": latest.created_at.isoformat(),
                }
            )
        return summaries

    @application.post(
        "/projects/drafts",
        response_model=ScopeVersionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["scope-versions"],
    )
    async def create_initial_draft(
        payload: TranscriptInputRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
        cfg: MeetingScopeSettings = Depends(get_settings),
    ) -> ScopeVersionResponse:
        docs = _load_docs_from_request(payload)
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        try:
            return await service.create_initial_draft(
                docs,
                created_by=payload.created_by,
                pricing_config=_resolve_pricing(payload, cfg),
                idempotency_key=idempotency_key,
            )
        finally:
            await pipeline.aclose()

    @application.post(
        "/projects/{project_id}/followup-diff",
        response_model=ScopeVersionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["scope-versions"],
    )
    async def create_followup_diff(
        project_id: str,
        payload: TranscriptInputRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
        cfg: MeetingScopeSettings = Depends(get_settings),
    ) -> ScopeVersionResponse:
        followup_docs = _load_docs_from_request(payload)
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        baseline_rec = service.get_latest_approved_baseline(project_id)
        if baseline_rec is None:
            await pipeline.aclose()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"No approved baseline exists for project '{project_id}'.",
            )

        # Reconstruct baseline meeting documents from sample transcripts matching baseline meeting_ids
        baseline_docs: list[TranscriptDocument] = []
        for path in sorted(TRANSCRIPTS_DIR.glob("meeting_*.txt")):
            doc = load_transcript_file(path)
            if doc.meeting_id in (baseline_rec.meeting_ids or []):
                baseline_docs.append(doc)

        try:
            return await service.create_followup_diff_draft(
                project_id=project_id,
                baseline_docs=baseline_docs,
                followup_docs=followup_docs,
                created_by=payload.created_by,
                pricing_config=_resolve_pricing(payload, cfg),
                idempotency_key=idempotency_key,
            )
        except NoApprovedBaselineError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc
        finally:
            await pipeline.aclose()

    @application.post(
        "/versions/{version_id}/approve",
        response_model=ScopeVersionResponse,
        tags=["scope-versions"],
    )
    async def approve_version(
        version_id: str,
        payload: VersionReviewActionRequest,
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
    ) -> ScopeVersionResponse:
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        try:
            return service.approve_version(
                version_id,
                reviewer_id=payload.reviewer_id,
                review_notes=payload.review_notes,
            )
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except InvalidVersionStateError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        finally:
            await pipeline.aclose()

    @application.post(
        "/versions/{version_id}/reject",
        response_model=ScopeVersionResponse,
        tags=["scope-versions"],
    )
    async def reject_version(
        version_id: str,
        payload: VersionReviewActionRequest,
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
    ) -> ScopeVersionResponse:
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        try:
            return service.reject_version(
                version_id,
                reviewer_id=payload.reviewer_id,
                review_notes=payload.review_notes,
            )
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except InvalidVersionStateError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        finally:
            await pipeline.aclose()

    @application.post(
        "/versions/{version_id}/release",
        response_model=ScopeVersionResponse,
        tags=["scope-versions"],
    )
    async def release_version(
        version_id: str,
        payload: ReleaseProposalRequest,
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
    ) -> ScopeVersionResponse:
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        try:
            return service.release_to_client(version_id, actor=payload.actor)
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except UnapprovedReleaseBlockedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        finally:
            await pipeline.aclose()

    @application.get(
        "/projects/{project_id}/versions",
        response_model=ScopeVersionHistoryResponse,
        tags=["scope-versions"],
    )
    async def get_project_versions(
        project_id: str,
        db: Session = Depends(get_task3_db),
        pipeline: TranscriptToScopePipeline = Depends(get_scope_pipeline),
    ) -> ScopeVersionHistoryResponse:
        service = ScopeApprovalService(db=db, pipeline=pipeline)
        try:
            return service.get_version_history(project_id)
        finally:
            await pipeline.aclose()

    return application


app = create_task3_app()
