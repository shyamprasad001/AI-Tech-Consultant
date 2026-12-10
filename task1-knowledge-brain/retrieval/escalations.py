"""Human escalation workflow, versioned knowledge publishing, and eval case logging."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.models import (
    EscalationRecord,
    EvaluationCaseRecord,
    VersionedKnowledgeRecord,
    utcnow,
)
from app.schemas import (
    EscalationCreateRequest,
    EscalationPriority,
    EscalationResolveRequest,
    EscalationStatus,
    KnowledgeScope,
)
from retrieval.chunker import ArticleChunk
from retrieval.vector_store import HybridRetriever


class EscalationNotFoundError(Exception):
    """Raised when an escalation ID does not exist."""


class EscalationAlreadyResolvedError(Exception):
    """Raised when attempting to resolve an already-resolved escalation."""


class EscalationValidationError(Exception):
    """Raised when resolution scope constraints are invalid."""


class EscalationService:
    """Manages escalation tickets, versioned human answers, and evaluation cases."""

    def __init__(
        self,
        *,
        db: Session,
        retriever: HybridRetriever | None = None,
        eval_cases_path: str | Path | None = None,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.eval_cases_path = Path(eval_cases_path) if eval_cases_path is not None else None

    def create_escalation(
        self,
        payload: EscalationCreateRequest,
        *,
        retrieved_context: list[dict] | None = None,
    ) -> EscalationRecord:
        record = EscalationRecord(
            status=EscalationStatus.OPEN.value,
            query=payload.query,
            reason=payload.reason,
            priority=payload.priority.value,
            conversation_id=payload.conversation_id,
            requester_email=payload.requester_email,
            context_summary=payload.context_summary,
            retrieved_context=list(retrieved_context or []),
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def list_escalations(
        self,
        *,
        status_filter: EscalationStatus | None = None,
        limit: int = 50,
    ) -> tuple[int, list[EscalationRecord]]:
        count_stmt = select(func.count()).select_from(EscalationRecord)
        query_stmt = select(EscalationRecord).order_by(desc(EscalationRecord.created_at)).limit(limit)
        if status_filter is not None:
            count_stmt = count_stmt.where(EscalationRecord.status == status_filter.value)
            query_stmt = query_stmt.where(EscalationRecord.status == status_filter.value)

        total = int(self.db.scalar(count_stmt) or 0)
        items = list(self.db.scalars(query_stmt))
        return total, items

    def get_escalation(self, escalation_id: str) -> EscalationRecord:
        record = self.db.get(EscalationRecord, escalation_id)
        if record is None:
            raise EscalationNotFoundError(f"Escalation '{escalation_id}' not found.")
        return record

    def resolve_escalation(
        self,
        escalation_id: str,
        payload: EscalationResolveRequest,
    ) -> EscalationRecord:
        record = self.db.get(EscalationRecord, escalation_id)
        if record is None:
            raise EscalationNotFoundError(f"Escalation '{escalation_id}' not found.")
        if record.status == EscalationStatus.RESOLVED.value:
            raise EscalationAlreadyResolvedError(
                f"Escalation '{escalation_id}' is already resolved."
            )

        if (
            payload.knowledge_scope == KnowledgeScope.ACCOUNT_SPECIFIC
            and not payload.applicable_account_id
        ):
            raise EscalationValidationError(
                "applicable_account_id is required when knowledge_scope is 'account_specific'."
            )

        now = utcnow()
        approved_answer = (payload.approved_answer or payload.resolution_notes).strip()

        record.status = EscalationStatus.RESOLVED.value
        record.resolved_by = payload.resolved_by
        record.resolution_notes = payload.resolution_notes
        record.approved_answer = approved_answer
        record.verified_sources = list(payload.verified_sources)
        record.resolved_at = now
        record.updated_at = now

        if payload.publish_to_knowledge_base:
            knowledge_rec = self._publish_versioned_knowledge(
                record=record,
                approved_answer=approved_answer,
                payload=payload,
                now=now,
            )
            record.knowledge_record_id = knowledge_rec.knowledge_id

        eval_case = self._append_eval_case(
            record=record,
            approved_answer=approved_answer,
            payload=payload,
            now=now,
        )
        record.eval_case_id = eval_case.case_id

        self.db.commit()
        self.db.refresh(record)
        return record

    def _publish_versioned_knowledge(
        self,
        *,
        record: EscalationRecord,
        approved_answer: str,
        payload: EscalationResolveRequest,
        now: datetime,
    ) -> VersionedKnowledgeRecord:
        # Supersede any prior active knowledge entries for the same query + scope + account
        prior_stmt = select(VersionedKnowledgeRecord).where(
            VersionedKnowledgeRecord.query == record.query,
            VersionedKnowledgeRecord.scope == payload.knowledge_scope.value,
            VersionedKnowledgeRecord.status == "active",
        )
        if payload.applicable_account_id is not None:
            prior_stmt = prior_stmt.where(
                VersionedKnowledgeRecord.applicable_account_id == payload.applicable_account_id
            )
        else:
            prior_stmt = prior_stmt.where(
                VersionedKnowledgeRecord.applicable_account_id.is_(None)
            )

        prior_records = list(self.db.scalars(prior_stmt))
        next_version = max((r.version for r in prior_records), default=0) + 1

        for prior in prior_records:
            prior.status = "superseded"
            if self.retriever is not None:
                self.retriever.deactivate_article(f"kb-escalation-{prior.knowledge_id}")

        knowledge_id = f"vk-{uuid4().hex[:12]}"
        review_due_at = (
            now + timedelta(days=payload.review_after_days)
            if payload.review_after_days is not None
            else None
        )
        vk_record = VersionedKnowledgeRecord(
            knowledge_id=knowledge_id,
            escalation_id=record.id,
            version=next_version,
            status="active",
            query=record.query,
            approved_answer=approved_answer,
            verified_sources=list(payload.verified_sources),
            scope=payload.knowledge_scope.value,
            applicable_account_id=payload.applicable_account_id,
            expires_at=payload.expires_at,
            review_due_at=review_due_at,
            approved_by=payload.resolved_by,
            created_at=now,
        )
        self.db.add(vk_record)

        if self.retriever is not None:
            article_id = f"kb-escalation-{knowledge_id}"
            source_url = (
                payload.verified_sources[0]
                if payload.verified_sources
                else f"escalation://{record.id}"
            )
            content_text = (
                f"Question: {record.query}\n"
                f"Approved Answer (v{next_version}, scope={payload.knowledge_scope.value}): "
                f"{approved_answer}"
            )
            if payload.verified_sources:
                content_text += "\nVerified Sources: " + ", ".join(payload.verified_sources)

            chunk = ArticleChunk(
                chunk_id=f"{article_id}::chunk::0",
                article_id=article_id,
                article_title=f"Expert Resolution (v{next_version}): {record.query[:72]}",
                source_url=source_url,
                section_heading=f"Human-Verified Knowledge ({payload.knowledge_scope.value})",
                heading_hierarchy=[
                    "Human-Verified Knowledge",
                    payload.knowledge_scope.value,
                ],
                chunk_index=0,
                content=content_text,
                char_count=len(content_text),
                lastmod=now.isoformat(),
                content_sha256=hashlib.sha256(content_text.encode("utf-8")).hexdigest(),
                image_refs=[],
            )
            self.retriever.index_article_chunks(
                article_id,
                [chunk],
                active=True,
                knowledge_scope=payload.knowledge_scope.value,
                applicable_account_id=payload.applicable_account_id,
                expires_at=payload.expires_at.isoformat() if payload.expires_at else None,
                review_due_at=review_due_at.isoformat() if review_due_at else None,
                source_type="human_verified_escalation",
                knowledge_version=next_version,
            )

        return vk_record

    def _append_eval_case(
        self,
        *,
        record: EscalationRecord,
        approved_answer: str,
        payload: EscalationResolveRequest,
        now: datetime,
    ) -> EvaluationCaseRecord:
        case_id = f"eval-{uuid4().hex[:12]}"
        eval_record = EvaluationCaseRecord(
            case_id=case_id,
            escalation_id=record.id,
            query=record.query,
            expected_answer=approved_answer,
            verified_sources=list(payload.verified_sources),
            scope=payload.knowledge_scope.value,
            applicable_account_id=payload.applicable_account_id,
            created_at=now,
        )
        self.db.add(eval_record)

        if self.eval_cases_path is not None:
            self.eval_cases_path.parent.mkdir(parents=True, exist_ok=True)
            line_obj = {
                "case_id": case_id,
                "escalation_id": record.id,
                "query": record.query,
                "expected_answer": approved_answer,
                "verified_sources": list(payload.verified_sources),
                "scope": payload.knowledge_scope.value,
                "applicable_account_id": payload.applicable_account_id,
                "created_at": now.isoformat(),
            }
            with self.eval_cases_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line_obj) + "\n")

        return eval_record
