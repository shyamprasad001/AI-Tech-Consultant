"""FastAPI application entrypoint and Task 1 API endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import SessionLocal, check_db_health, get_db, init_db
from app.models import EscalationRecord, IngestionRunRecord, Task1AuditLogRecord, utcnow
from app.observability import RequestCorrelationMiddleware, get_current_request_id
from app.schemas import (
    DatabaseHealth,
    EscalationCreateRequest,
    EscalationListResponse,
    EscalationPriority,
    EscalationResolveRequest,
    EscalationResponse,
    EscalationStatus,
    HealthResponse,
    HealthStatus,
    IngestionJobStatus,
    IngestionRollbackResponse,
    IngestionRunRequest,
    IngestionRunResponse,
    IngestionRunSummary,
    IngestionStatusResponse,
    IngestionSummaryReport,
    QueryRequest,
    QueryResponse,
)
from ingestion.crawler import CrawlerConfig
from ingestion.incremental import IncrementalIngestionPipeline, rollback_ingestion_run
from ingestion.sitemap import DEFAULT_SITEMAP_URL
from multimodal.vision import ImageInspectionService
from retrieval.escalations import (
    EscalationAlreadyResolvedError,
    EscalationNotFoundError,
    EscalationService,
    EscalationValidationError,
)
from retrieval.rag import (
    ClaudeAnswerClient,
    GroundedRAGService,
    LLMTimeoutError,
    LLMUpstreamError,
    RAGConfigurationError,
    RetrievalFailureError,
)
from retrieval.vector_store import HybridRetriever, create_retriever


def _to_ingestion_summary(record: IngestionRunRecord) -> IngestionRunSummary:
    summary_model = (
        IngestionSummaryReport.model_validate(record.summary_json)
        if record.summary_json
        else None
    )
    return IngestionRunSummary(
        run_id=record.id,
        status=IngestionJobStatus(record.status),
        source_label=record.source_label,
        seed_urls=list(record.seed_urls or []),
        pages_discovered=record.pages_discovered,
        pages_indexed=record.pages_indexed,
        images_extracted=record.images_extracted,
        version_number=record.version_number,
        summary=summary_model,
        error_message=record.error_message,
        created_at=record.created_at,
        updated_at=record.updated_at,
        completed_at=record.completed_at,
    )


def _to_escalation_response(record: EscalationRecord) -> EscalationResponse:
    return EscalationResponse(
        escalation_id=record.id,
        status=EscalationStatus(record.status),
        query=record.query,
        reason=record.reason,
        priority=EscalationPriority(record.priority),
        conversation_id=record.conversation_id,
        requester_email=record.requester_email,
        context_summary=record.context_summary,
        retrieved_context=list(record.retrieved_context or []),
        resolved_by=record.resolved_by,
        resolution_notes=record.resolution_notes,
        approved_answer=record.approved_answer,
        verified_sources=list(record.verified_sources or []),
        knowledge_record_id=record.knowledge_record_id,
        eval_case_id=record.eval_case_id,
        created_at=record.created_at,
        updated_at=record.updated_at,
        resolved_at=record.resolved_at,
    )


def get_retriever(
    db: Session = Depends(get_db),
    cfg: Settings = Depends(get_settings),
) -> HybridRetriever:
    """FastAPI dependency returning the configured HybridRetriever."""
    return create_retriever(db=db, settings=cfg)


def get_rag_service(
    db: Session = Depends(get_db),
    retriever: HybridRetriever = Depends(get_retriever),
    cfg: Settings = Depends(get_settings),
) -> GroundedRAGService:
    """FastAPI dependency assembling the grounded RAG service."""
    return GroundedRAGService(
        retriever=retriever,
        generator=ClaudeAnswerClient.from_settings(cfg),
        db=db,
    )


def get_ingestion_pipeline(
    db: Session = Depends(get_db),
    retriever: HybridRetriever = Depends(get_retriever),
    cfg: Settings = Depends(get_settings),
) -> IncrementalIngestionPipeline:
    """FastAPI dependency assembling the incremental ingestion pipeline."""
    image_service = ImageInspectionService.from_settings(db=db, settings=cfg)
    return IncrementalIngestionPipeline(
        db=db,
        retriever=retriever,
        settings=cfg,
        crawler_config=CrawlerConfig.from_settings(cfg),
        image_service=image_service,
    )


def _record_task1_audit(
    db: Session,
    *,
    event_type: str,
    actor: str,
    details: dict[str, object],
) -> None:
    db.add(
        Task1AuditLogRecord(
            request_id=get_current_request_id(),
            event_type=event_type,
            actor=actor,
            details=details,
        )
    )
    db.commit()


def _run_ingestion_in_background(
    run_id: str,
    sitemap_url: str,
    source_label: str,
    max_pages: int,
    full_refresh: bool,
    enable_vision: bool,
) -> None:
    settings = get_settings()
    with SessionLocal() as db:
        retriever = create_retriever(db=db, settings=settings)
        image_service = (
            ImageInspectionService.from_settings(db=db, settings=settings)
            if enable_vision
            else None
        )
        pipeline = IncrementalIngestionPipeline(
            db=db,
            retriever=retriever,
            settings=settings,
            crawler_config=CrawlerConfig.from_settings(settings, max_pages=max_pages),
            image_service=image_service,
        )
        pipeline.run(
            sitemap_url=sitemap_url,
            source_label=source_label,
            max_pages=max_pages,
            full_refresh=full_refresh,
            enable_vision=enable_vision,
            existing_run_id=run_id,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize relational database schema on startup."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the Task 1 FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title="Task 1 — Knowledge Brain API",
        version=settings.service_version,
        description=(
            "API for grounded product Q&A, multimodal ingestion, rollback, "
            "and human escalation workflows."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(RequestCorrelationMiddleware)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health(
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
    ) -> HealthResponse | JSONResponse:
        db_ok, dialect, detail = check_db_health(db)
        db_status = HealthStatus.OK if db_ok else HealthStatus.DEGRADED
        payload = HealthResponse(
            status=db_status,
            service=cfg.service_name,
            version=cfg.service_version,
            environment=cfg.app_env,
            database=DatabaseHealth(status=db_status, dialect=dialect, detail=detail),
            timestamp=utcnow(),
        )
        if not db_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(mode="json"),
            )
        return payload

    @application.post("/query", response_model=QueryResponse, tags=["query"])
    def query_knowledge_brain(
        payload: QueryRequest,
        db: Session = Depends(get_db),
        rag_service: GroundedRAGService = Depends(get_rag_service),
    ) -> QueryResponse:
        try:
            result = rag_service.answer_query(payload)
            _record_task1_audit(
                db,
                event_type="query_abstained" if result.insufficient_evidence else "query_grounded",
                actor="task1_rag",
                details={
                    "grounded": result.grounded,
                    "insufficient_evidence": result.insufficient_evidence,
                    "insufficiency_reason": result.insufficiency_reason,
                    "citation_count": len(result.citations),
                    "escalation_id": result.escalation.escalation_id,
                },
            )
            return result
        except RAGConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except RetrievalFailureError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Knowledge service unavailable: {exc}",
            ) from exc
        except LLMTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except LLMUpstreamError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    @application.post(
        "/ingestion/run",
        response_model=IngestionRunResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["ingestion"],
    )
    def trigger_ingestion_run(
        payload: IngestionRunRequest,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db),
        pipeline: IncrementalIngestionPipeline = Depends(get_ingestion_pipeline),
    ) -> IngestionRunResponse:
        seed_urls = [str(url) for url in payload.seed_urls]
        sitemap_url = seed_urls[0] if seed_urls else DEFAULT_SITEMAP_URL

        if payload.dry_run:
            record = IngestionRunRecord(
                status=IngestionJobStatus.QUEUED.value,
                source_label=payload.source_label,
                seed_urls=seed_urls,
                full_refresh=payload.full_refresh,
                max_pages=payload.max_pages,
                dry_run=True,
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            return IngestionRunResponse(
                run_id=record.id,
                status=IngestionJobStatus(record.status),
                source_label=record.source_label,
                seed_urls=list(record.seed_urls or []),
                full_refresh=record.full_refresh,
                max_pages=record.max_pages,
                dry_run=record.dry_run,
                version_number=record.version_number,
                summary=None,
                message="Dry-run ingestion job recorded.",
                created_at=record.created_at,
            )

        if payload.execute_sync:
            record, summary = pipeline.run(
                sitemap_url=sitemap_url,
                source_label=payload.source_label,
                max_pages=payload.max_pages,
                full_refresh=payload.full_refresh,
                enable_vision=payload.enable_vision,
            )
            return IngestionRunResponse(
                run_id=record.id,
                status=IngestionJobStatus(record.status),
                source_label=record.source_label,
                seed_urls=list(record.seed_urls or []),
                full_refresh=record.full_refresh,
                max_pages=record.max_pages,
                dry_run=record.dry_run,
                version_number=record.version_number,
                summary=summary,
                message="Incremental ingestion run completed.",
                created_at=record.created_at,
            )

        record = IngestionRunRecord(
            status=IngestionJobStatus.QUEUED.value,
            source_label=payload.source_label,
            seed_urls=[sitemap_url],
            full_refresh=payload.full_refresh,
            max_pages=payload.max_pages,
            dry_run=False,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        background_tasks.add_task(
            _run_ingestion_in_background,
            record.id,
            sitemap_url,
            payload.source_label,
            payload.max_pages,
            payload.full_refresh,
            payload.enable_vision,
        )
        return IngestionRunResponse(
            run_id=record.id,
            status=IngestionJobStatus(record.status),
            source_label=record.source_label,
            seed_urls=list(record.seed_urls or []),
            full_refresh=record.full_refresh,
            max_pages=record.max_pages,
            dry_run=record.dry_run,
            version_number=record.version_number,
            summary=None,
            message="Incremental ingestion run queued in background.",
            created_at=record.created_at,
        )

    @application.get("/ingestion/status", response_model=IngestionStatusResponse, tags=["ingestion"])
    def get_ingestion_status(
        run_id: str | None = Query(default=None, description="Optional specific ingestion run ID."),
        limit: int = Query(default=10, ge=1, le=100, description="Max recent runs to return."),
        db: Session = Depends(get_db),
    ) -> IngestionStatusResponse:
        if run_id is not None:
            record = db.get(IngestionRunRecord, run_id)
            if record is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Ingestion run '{run_id}' not found.",
                )
            summary = _to_ingestion_summary(record)
            return IngestionStatusResponse(total_runs=1, latest_run=summary, runs=[summary])

        total_runs = db.scalar(select(func.count()).select_from(IngestionRunRecord)) or 0
        records = list(
            db.scalars(
                select(IngestionRunRecord)
                .order_by(desc(IngestionRunRecord.created_at))
                .limit(limit)
            )
        )
        summaries = [_to_ingestion_summary(record) for record in records]
        return IngestionStatusResponse(
            total_runs=total_runs,
            latest_run=summaries[0] if summaries else None,
            runs=summaries,
        )

    @application.post(
        "/ingestion/{run_id}/rollback",
        response_model=IngestionRollbackResponse,
        tags=["ingestion"],
    )
    def rollback_ingestion(
        run_id: str,
        db: Session = Depends(get_db),
        retriever: HybridRetriever = Depends(get_retriever),
    ) -> IngestionRollbackResponse:
        try:
            return rollback_ingestion_run(db=db, retriever=retriever, run_id=run_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    @application.get("/escalations", response_model=EscalationListResponse, tags=["escalations"])
    def list_escalations(
        status_filter: EscalationStatus | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_db),
    ) -> EscalationListResponse:
        service = EscalationService(db=db)
        total, items = service.list_escalations(status_filter=status_filter, limit=limit)
        return EscalationListResponse(
            total=total,
            items=[_to_escalation_response(item) for item in items],
        )

    @application.get(
        "/escalations/{escalation_id}",
        response_model=EscalationResponse,
        tags=["escalations"],
    )
    def get_escalation(
        escalation_id: str,
        db: Session = Depends(get_db),
    ) -> EscalationResponse:
        service = EscalationService(db=db)
        try:
            record = service.get_escalation(escalation_id)
        except EscalationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return _to_escalation_response(record)

    @application.post(
        "/escalations",
        response_model=EscalationResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["escalations"],
    )
    def create_escalation(
        payload: EscalationCreateRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: Session = Depends(get_db),
    ) -> EscalationResponse:
        if idempotency_key:
            existing = db.scalar(
                select(EscalationRecord).where(
                    EscalationRecord.idempotency_key == idempotency_key
                )
            )
            if existing is not None:
                _record_task1_audit(
                    db,
                    event_type="escalation_duplicate_suppressed",
                    actor="task1_escalations",
                    details={"escalation_id": existing.id, "idempotency_key": idempotency_key},
                )
                return _to_escalation_response(existing)

        service = EscalationService(db=db)
        record = service.create_escalation(payload)
        if idempotency_key:
            record.idempotency_key = idempotency_key
            db.commit()
            db.refresh(record)

        _record_task1_audit(
            db,
            event_type="escalation_created",
            actor=payload.requester_email or "api_client",
            details={"escalation_id": record.id, "reason": record.reason},
        )
        return _to_escalation_response(record)

    @application.post(
        "/escalations/{escalation_id}/resolve",
        response_model=EscalationResponse,
        tags=["escalations"],
    )
    def resolve_escalation(
        escalation_id: str,
        payload: EscalationResolveRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: Session = Depends(get_db),
        retriever: HybridRetriever = Depends(get_retriever),
        cfg: Settings = Depends(get_settings),
    ) -> EscalationResponse:
        if idempotency_key:
            existing = db.get(EscalationRecord, escalation_id)
            if (
                existing is not None
                and existing.status == EscalationStatus.RESOLVED.value
                and existing.resolve_idempotency_key == idempotency_key
            ):
                return _to_escalation_response(existing)

        service = EscalationService(
            db=db,
            retriever=retriever,
            eval_cases_path=cfg.eval_cases_path,
        )
        try:
            record = service.resolve_escalation(escalation_id, payload)
        except EscalationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except EscalationAlreadyResolvedError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except EscalationValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        if idempotency_key:
            record.resolve_idempotency_key = idempotency_key
            db.commit()
            db.refresh(record)

        _record_task1_audit(
            db,
            event_type="escalation_resolved",
            actor=payload.resolved_by,
            details={
                "escalation_id": record.id,
                "knowledge_record_id": record.knowledge_record_id,
                "eval_case_id": record.eval_case_id,
            },
        )
        return _to_escalation_response(record)

    @application.get("/audit-logs", tags=["system"])
    def list_audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_db),
    ) -> list[dict[str, object]]:
        rows = list(
            db.scalars(select(Task1AuditLogRecord).order_by(desc(Task1AuditLogRecord.id)).limit(limit))
        )
        return [
            {
                "id": row.id,
                "request_id": row.request_id,
                "event_type": row.event_type,
                "actor": row.actor,
                "details": row.details,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]

    return application


app = create_app()
