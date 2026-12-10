"""Pure-Python FastAPI application exposing Task 2 review, autonomy, and feedback APIs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from inbox_agent.autonomy import (
    AutonomyNotEligibleError,
    AutonomyPolicyEngine,
    HighRiskAutonomyLockedError,
)
from inbox_agent.config import InboxAgentSettings, get_settings
from inbox_agent.database import check_task2_db_health, get_task2_db, init_task2_db
from inbox_agent.dataset import get_all_emails
from inbox_agent.feedback import (
    PromptFeedbackManager,
    PromptPromotionRejectedError,
    PromptRollbackError,
    PromptVersionNotFoundError,
    to_prompt_version_response,
)
from inbox_agent.models import AuditLogRecord, OutboundSendLogRecord
from inbox_agent.observability import RequestCorrelationMiddleware
from inbox_agent.pipeline import InboxAgentPipeline
from inbox_agent.review_service import (
    InboxReviewService,
    ReviewAlreadyFinalizedError,
    ReviewNotFoundError,
    ReviewValidationError,
    Task1UnavailableApprovalError,
    to_outbound_response,
    to_review_response,
)
from inbox_agent.schemas import (
    ApprovalOutcome,
    AutonomyStatusResponse,
    AutonomyToggleRequest,
    EmailCategory,
    IncomingEmail,
    IngestEmailResponse,
    OutboundSendResponse,
    PromptCandidateCreateRequest,
    PromptPromoteRequest,
    PromptRollbackRequest,
    PromptVersionResponse,
    ReviewActionRequest,
    ReviewItemResponse,
    ReviewListResponse,
)
from inbox_agent.sender import DuplicateSendError


def get_inbox_pipeline(
    cfg: InboxAgentSettings = Depends(get_settings),
) -> InboxAgentPipeline:
    """FastAPI dependency returning the configured InboxAgentPipeline."""
    use_claude = bool(
        cfg.anthropic_api_key and cfg.anthropic_api_key != "your_anthropic_api_key_here"
    )
    return InboxAgentPipeline.from_settings(cfg, use_claude=use_claude)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize Task 2 database tables and baseline prompt version v1."""
    init_task2_db()
    yield


def create_task2_app() -> FastAPI:
    """Create and configure the Task 2 FastAPI application."""
    cfg = get_settings()
    application = FastAPI(
        title="Task 2 — Inbox Agent Review & Autonomy API",
        version="0.1.0",
        description=(
            "Python-only human review workflow, simulated outbound sender, "
            "20-consecutive-unedited-draft rule, and versioned feedback learning."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(RequestCorrelationMiddleware)

    @application.get("/health", tags=["system"])
    async def health(
        db: Session = Depends(get_task2_db),
        pipeline: InboxAgentPipeline = Depends(get_inbox_pipeline),
    ) -> dict[str, object]:
        db_ok, dialect, detail = check_task2_db_health(db)
        task1_ok = await pipeline.knowledge_client.check_health()
        return {
            "status": "ok" if db_ok else "degraded",
            "service": "task2-inbox-agent",
            "database": {"status": "ok" if db_ok else "degraded", "dialect": dialect, "detail": detail},
            "task1_knowledge_brain": {"reachable": task1_ok, "base_url": pipeline.knowledge_client.base_url},
        }

    @application.get("/dataset/samples", tags=["dataset"])
    async def list_dataset_samples(
        limit: int = Query(default=10, ge=1, le=56),
    ) -> list[dict[str, object]]:
        """Expose representative customer email fixtures for UI demo ingestion."""
        emails = get_all_emails()
        seen_cats: set[str] = set()
        selected = []
        for item in emails:
            cat = item.category.value
            if cat not in seen_cats:
                seen_cats.add(cat)
                selected.append(item)
        for item in emails:
            if len(selected) >= limit:
                break
            if item not in selected:
                selected.append(item)
        return [
            {
                "id": e.id,
                "sender_email": e.sender_email,
                "sender_name": e.sender_name,
                "account_id": e.account_id,
                "thread_id": e.thread_id,
                "subject": e.subject,
                "body": e.body,
                "category": e.category.value,
                "expected_urgency": e.expected_urgency.value,
                "risk_level": e.risk_level.value,
            }
            for e in selected[:limit]
        ]

    @application.post(
        "/emails/ingest",
        response_model=IngestEmailResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["reviews"],
    )
    async def ingest_email(
        payload: IncomingEmail,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: Session = Depends(get_task2_db),
        pipeline: InboxAgentPipeline = Depends(get_inbox_pipeline),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> IngestEmailResponse:
        service = InboxReviewService(db=db, pipeline=pipeline, settings=settings)
        return await service.ingest_email(payload, idempotency_key=idempotency_key)

    @application.get("/reviews", response_model=ReviewListResponse, tags=["reviews"])
    async def list_reviews(
        outcome: ApprovalOutcome | None = Query(default=None),
        category: EmailCategory | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_task2_db),
        pipeline: InboxAgentPipeline = Depends(get_inbox_pipeline),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> ReviewListResponse:
        service = InboxReviewService(db=db, pipeline=pipeline, settings=settings)
        total, items = service.list_reviews(outcome=outcome, category=category, limit=limit)
        return ReviewListResponse(
            total=total,
            items=[to_review_response(item) for item in items],
        )

    @application.get("/reviews/{review_id}", response_model=ReviewItemResponse, tags=["reviews"])
    async def get_review(
        review_id: str,
        db: Session = Depends(get_task2_db),
        pipeline: InboxAgentPipeline = Depends(get_inbox_pipeline),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> ReviewItemResponse:
        service = InboxReviewService(db=db, pipeline=pipeline, settings=settings)
        try:
            record = service.get_review(review_id)
        except ReviewNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return to_review_response(record)

    @application.post("/reviews/{review_id}/action", tags=["reviews"])
    async def review_action(
        review_id: str,
        payload: ReviewActionRequest,
        db: Session = Depends(get_task2_db),
        pipeline: InboxAgentPipeline = Depends(get_inbox_pipeline),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> dict[str, object]:
        service = InboxReviewService(db=db, pipeline=pipeline, settings=settings)
        try:
            record, outbound = await service.apply_review_action(review_id, payload)
        except ReviewNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (
            ReviewAlreadyFinalizedError,
            DuplicateSendError,
            Task1UnavailableApprovalError,
        ) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ReviewValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc

        return {
            "review": to_review_response(record).model_dump(mode="json"),
            "outbound_send": outbound.model_dump(mode="json") if outbound else None,
        }

    @application.get("/autonomy/status", response_model=AutonomyStatusResponse, tags=["autonomy"])
    async def autonomy_status(
        db: Session = Depends(get_task2_db),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> AutonomyStatusResponse:
        return AutonomyPolicyEngine(db, settings=settings).get_status()

    @application.post("/autonomy/{category}/toggle", tags=["autonomy"])
    async def toggle_autonomy(
        category: EmailCategory,
        payload: AutonomyToggleRequest,
        db: Session = Depends(get_task2_db),
        settings: InboxAgentSettings = Depends(get_settings),
    ) -> dict[str, object]:
        engine_policy = AutonomyPolicyEngine(db, settings=settings)
        try:
            rec = engine_policy.toggle_autonomy(
                category=category,
                enabled=payload.enabled,
                actor=payload.actor,
                reason=payload.reason,
            )
        except HighRiskAutonomyLockedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except AutonomyNotEligibleError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return {
            "category": rec.category,
            "consecutive_unedited_count": rec.consecutive_unedited_count,
            "eligible_for_autonomy": rec.eligible_for_autonomy,
            "autonomy_enabled": rec.autonomy_enabled,
            "high_risk_locked": rec.high_risk_locked,
        }

    @application.get("/prompts/versions", response_model=list[PromptVersionResponse], tags=["prompts"])
    async def list_prompt_versions(
        db: Session = Depends(get_task2_db),
    ) -> list[PromptVersionResponse]:
        versions = PromptFeedbackManager(db).list_versions()
        return [to_prompt_version_response(v) for v in versions]

    @application.post(
        "/prompts/candidate",
        response_model=PromptVersionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["prompts"],
    )
    async def create_prompt_candidate(
        payload: PromptCandidateCreateRequest,
        db: Session = Depends(get_task2_db),
    ) -> PromptVersionResponse:
        candidate = PromptFeedbackManager(db).create_candidate_version(
            created_by=payload.created_by,
            min_occurrences=payload.min_occurrences,
            additional_patterns=payload.additional_patterns,
            notes=payload.notes,
        )
        return to_prompt_version_response(candidate)

    @application.post(
        "/prompts/{version_id}/evaluate",
        response_model=PromptVersionResponse,
        tags=["prompts"],
    )
    async def evaluate_prompt_version(
        version_id: str,
        db: Session = Depends(get_task2_db),
    ) -> PromptVersionResponse:
        try:
            evaluated = await PromptFeedbackManager(db).evaluate_version(version_id)
        except PromptVersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return to_prompt_version_response(evaluated)

    @application.post(
        "/prompts/{version_id}/promote",
        response_model=PromptVersionResponse,
        tags=["prompts"],
    )
    async def promote_prompt_version(
        version_id: str,
        payload: PromptPromoteRequest,
        db: Session = Depends(get_task2_db),
    ) -> PromptVersionResponse:
        try:
            promoted = PromptFeedbackManager(db).promote_version(
                version_id,
                actor=payload.actor,
                min_eval_score=payload.min_eval_score,
            )
        except PromptVersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except PromptPromotionRejectedError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return to_prompt_version_response(promoted)

    @application.post(
        "/prompts/rollback",
        response_model=PromptVersionResponse,
        tags=["prompts"],
    )
    async def rollback_prompt_version(
        payload: PromptRollbackRequest,
        db: Session = Depends(get_task2_db),
    ) -> PromptVersionResponse:
        try:
            restored = PromptFeedbackManager(db).rollback_version(
                actor=payload.actor,
                target_version_id=payload.target_version_id,
                reason=payload.reason,
            )
        except PromptVersionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except PromptRollbackError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return to_prompt_version_response(restored)

    @application.get("/outbound-logs", response_model=list[OutboundSendResponse], tags=["audit"])
    async def list_outbound_logs(
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_task2_db),
    ) -> list[OutboundSendResponse]:
        rows = list(
            db.scalars(
                select(OutboundSendLogRecord).order_by(desc(OutboundSendLogRecord.sent_at)).limit(limit)
            )
        )
        return [to_outbound_response(r) for r in rows]

    @application.get("/audit-logs", tags=["audit"])
    async def list_audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_task2_db),
    ) -> list[dict[str, object]]:
        rows = list(
            db.scalars(select(AuditLogRecord).order_by(desc(AuditLogRecord.id)).limit(limit))
        )
        return [
            {
                "id": r.id,
                "event_type": r.event_type,
                "review_id": r.review_id,
                "category": r.category,
                "actor": r.actor,
                "details": r.details_redacted,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    return application


app = create_task2_app()
