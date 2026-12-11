"""Human approval gate, approved-baseline enforcement, and append-only version audit history."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from agents.pipeline import TranscriptToScopePipeline
from app.models import ScopeAuditEventRecord, ScopeVersionRecord, utcnow
from app.observability import get_current_request_id
from app.schemas import (
    MeetingToScopePackage,
    PricingConfig,
    ScopeAuditEventResponse,
    ScopeChangeReport,
    ScopeVersionHistoryResponse,
    ScopeVersionResponse,
    ScopeVersionStatus,
    TranscriptDocument,
)
from app.scope_diff_loader import load_scope_diff_engine


class VersionNotFoundError(Exception):
    """Raised when a requested scope version ID does not exist."""


class InvalidVersionStateError(Exception):
    """Raised when attempting an invalid lifecycle transition on a scope version."""


class NoApprovedBaselineError(Exception):
    """Raised when a follow-up diff is requested before any baseline version is approved."""


class UnapprovedReleaseBlockedError(Exception):
    """Raised when attempting to release an unapproved or non-active scope/proposal."""


def _to_version_response(record: ScopeVersionRecord) -> ScopeVersionResponse:
    return ScopeVersionResponse(
        version_id=record.version_id,
        project_id=record.project_id,
        version_number=record.version_number,
        status=ScopeVersionStatus(record.status),
        parent_version_id=record.parent_version_id,
        meeting_ids=list(record.meeting_ids or []),
        package=MeetingToScopePackage.model_validate(record.package_json),
        change_report=(
            ScopeChangeReport.model_validate(record.change_report_json)
            if record.change_report_json
            else None
        ),
        estimate_summary=dict(record.estimate_summary_json or {}),
        assumptions=list(record.assumptions or []),
        unresolved_questions=list(record.unresolved_questions or []),
        created_by=record.created_by,
        reviewed_by=record.reviewed_by,
        review_notes=record.review_notes,
        approved_at=record.approved_at,
        released_to_client=record.released_to_client,
        released_at=record.released_at,
        created_at=record.created_at,
    )


def _to_audit_response(record: ScopeAuditEventRecord) -> ScopeAuditEventResponse:
    return ScopeAuditEventResponse(
        id=record.id,
        project_id=record.project_id,
        version_id=record.version_id,
        event_type=record.event_type,
        actor=record.actor,
        details=dict(record.details or {}),
        created_at=record.created_at,
    )


class ScopeApprovalService:
    """Manages immutable scope/proposal versions, baseline diffs, and mandatory approval gates."""

    def __init__(
        self,
        *,
        db: Session,
        pipeline: TranscriptToScopePipeline,
        diff_analyzer=None,
    ) -> None:
        self.db = db
        self.pipeline = pipeline
        if diff_analyzer is not None:
            self.diff_analyzer = diff_analyzer
        else:
            diff_mod = load_scope_diff_engine()
            self.diff_analyzer = diff_mod.DeterministicScopeDiffAnalyzer()

    def _append_audit(
        self,
        *,
        project_id: str,
        version_id: str,
        event_type: str,
        actor: str,
        details: dict[str, object],
    ) -> None:
        enriched = dict(details)
        req_id = get_current_request_id()
        if req_id and "request_id" not in enriched:
            enriched["request_id"] = req_id
        self.db.add(
            ScopeAuditEventRecord(
                project_id=project_id,
                version_id=version_id,
                event_type=event_type,
                actor=actor,
                details=enriched,
            )
        )
        self.db.commit()

    def get_latest_approved_baseline(self, project_id: str) -> ScopeVersionRecord | None:
        """Return the active approved baseline version for `project_id`, never unapproved drafts."""
        return self.db.scalar(
            select(ScopeVersionRecord)
            .where(
                ScopeVersionRecord.project_id == project_id,
                ScopeVersionRecord.status == ScopeVersionStatus.APPROVED.value,
            )
            .order_by(desc(ScopeVersionRecord.version_number))
        )

    def _next_version_number(self, project_id: str) -> int:
        max_ver = self.db.scalar(
            select(func.max(ScopeVersionRecord.version_number)).where(
                ScopeVersionRecord.project_id == project_id
            )
        )
        return int(max_ver or 0) + 1

    def _persist_version(
        self,
        *,
        project_id: str,
        package: MeetingToScopePackage,
        created_by: str,
        idempotency_key: str | None = None,
        parent_version_id: str | None = None,
        change_report: ScopeChangeReport | None = None,
    ) -> ScopeVersionRecord:
        ver_num = self._next_version_number(project_id)
        version_id = f"{project_id}::v{ver_num}"
        pricing = package.proposal.effort_and_pricing
        est = package.estimates
        est_summary = {
            "low_hours": est.total_low_hours,
            "likely_hours": est.total_likely_hours,
            "high_hours": est.total_high_hours,
            "currency": pricing.currency,
            "hourly_rate": pricing.hourly_rate,
            "low_total": pricing.low_total,
            "likely_total": pricing.likely_total,
            "high_total": pricing.high_total,
        }

        record = ScopeVersionRecord(
            version_id=version_id,
            project_id=project_id,
            version_number=ver_num,
            status=ScopeVersionStatus.DRAFT.value,
            idempotency_key=idempotency_key,
            parent_version_id=parent_version_id,
            meeting_ids=list(package.project_view.meeting_ids),
            package_json=package.model_dump(mode="json"),
            change_report_json=change_report.model_dump(mode="json") if change_report else None,
            estimate_summary_json=est_summary,
            assumptions=list(package.scope_of_work.assumptions_and_dependencies),
            unresolved_questions=list(package.scope_of_work.open_questions_and_risks),
            created_by=created_by,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    async def create_initial_draft(
        self,
        docs: Sequence[TranscriptDocument],
        *,
        created_by: str,
        pricing_config: PricingConfig | None = None,
        idempotency_key: str | None = None,
    ) -> ScopeVersionResponse:
        """Process initial meeting(s) into a new unapproved draft version."""
        if idempotency_key:
            existing = self.db.scalar(
                select(ScopeVersionRecord).where(
                    ScopeVersionRecord.idempotency_key == idempotency_key
                )
            )
            if existing is not None:
                return _to_version_response(existing)

        package = await self.pipeline.build_full_package(docs, pricing_config=pricing_config)
        project_id = package.project_view.project_id
        record = self._persist_version(
            project_id=project_id,
            package=package,
            created_by=created_by,
            idempotency_key=idempotency_key,
        )
        self._append_audit(
            project_id=project_id,
            version_id=record.version_id,
            event_type="draft_created",
            actor=created_by,
            details={
                "version_number": record.version_number,
                "meeting_ids": record.meeting_ids,
                "likely_hours": package.estimates.total_likely_hours,
            },
        )
        return _to_version_response(record)

    async def create_followup_diff_draft(
        self,
        *,
        project_id: str,
        baseline_docs: Sequence[TranscriptDocument],
        followup_docs: Sequence[TranscriptDocument],
        created_by: str,
        pricing_config: PricingConfig | None = None,
        idempotency_key: str | None = None,
    ) -> ScopeVersionResponse:
        """Compare follow-up meetings against the approved baseline and save a new draft revision."""
        if idempotency_key:
            existing = self.db.scalar(
                select(ScopeVersionRecord).where(
                    ScopeVersionRecord.idempotency_key == idempotency_key
                )
            )
            if existing is not None:
                return _to_version_response(existing)

        baseline_rec = self.get_latest_approved_baseline(project_id)
        if baseline_rec is None:
            raise NoApprovedBaselineError(
                f"No approved baseline exists for project '{project_id}'. "
                "Approve an initial scope version before running follow-up diffing."
            )

        baseline_package = MeetingToScopePackage.model_validate(baseline_rec.package_json)
        combined_docs = [*baseline_docs, *followup_docs]
        revised_package = await self.pipeline.build_full_package(
            combined_docs,
            pricing_config=pricing_config,
        )
        followup_ids = [d.meeting_id for d in followup_docs]

        change_report = await self.diff_analyzer.compare(
            baseline_version_id=baseline_rec.version_id,
            baseline_version_number=baseline_rec.version_number,
            baseline_package=baseline_package,
            revised_package=revised_package,
            followup_meeting_ids=followup_ids,
        )

        record = self._persist_version(
            project_id=project_id,
            package=revised_package,
            created_by=created_by,
            idempotency_key=idempotency_key,
            parent_version_id=baseline_rec.version_id,
            change_report=change_report,
        )
        self._append_audit(
            project_id=project_id,
            version_id=record.version_id,
            event_type="followup_diff_created",
            actor=created_by,
            details={
                "baseline_version_id": baseline_rec.version_id,
                "followup_meeting_ids": followup_ids,
                "counts_by_category": change_report.counts_by_category,
                "delta_likely_hours": change_report.estimate_diff.delta_likely_hours,
            },
        )
        return _to_version_response(record)

    def approve_version(
        self,
        version_id: str,
        *,
        reviewer_id: str,
        review_notes: str | None = None,
    ) -> ScopeVersionResponse:
        """Explicitly approve a draft version and supersede any prior approved baseline."""
        record = self.db.get(ScopeVersionRecord, version_id)
        if record is None:
            raise VersionNotFoundError(f"Scope version '{version_id}' not found.")
        if record.status != ScopeVersionStatus.DRAFT.value:
            raise InvalidVersionStateError(
                f"Only 'draft' versions can be approved; '{version_id}' is '{record.status}'."
            )

        prior_approved = list(
            self.db.scalars(
                select(ScopeVersionRecord).where(
                    ScopeVersionRecord.project_id == record.project_id,
                    ScopeVersionRecord.status == ScopeVersionStatus.APPROVED.value,
                )
            )
        )
        superseded_ids: list[str] = []
        for prior in prior_approved:
            prior.status = ScopeVersionStatus.SUPERSEDED.value
            superseded_ids.append(prior.version_id)

        now = utcnow()
        record.status = ScopeVersionStatus.APPROVED.value
        record.reviewed_by = reviewer_id
        record.review_notes = review_notes
        record.approved_at = now
        self.db.commit()
        self.db.refresh(record)

        self._append_audit(
            project_id=record.project_id,
            version_id=record.version_id,
            event_type="version_approved",
            actor=reviewer_id,
            details={
                "version_number": record.version_number,
                "superseded_version_ids": superseded_ids,
                "review_notes": review_notes,
            },
        )
        return _to_version_response(record)

    def reject_version(
        self,
        version_id: str,
        *,
        reviewer_id: str,
        review_notes: str | None = None,
    ) -> ScopeVersionResponse:
        """Reject a draft version so it can never be released or used as a baseline."""
        record = self.db.get(ScopeVersionRecord, version_id)
        if record is None:
            raise VersionNotFoundError(f"Scope version '{version_id}' not found.")
        if record.status != ScopeVersionStatus.DRAFT.value:
            raise InvalidVersionStateError(
                f"Only 'draft' versions can be rejected; '{version_id}' is '{record.status}'."
            )

        record.status = ScopeVersionStatus.REJECTED.value
        record.reviewed_by = reviewer_id
        record.review_notes = review_notes
        self.db.commit()
        self.db.refresh(record)

        self._append_audit(
            project_id=record.project_id,
            version_id=record.version_id,
            event_type="version_rejected",
            actor=reviewer_id,
            details={"version_number": record.version_number, "review_notes": review_notes},
        )
        return _to_version_response(record)

    def release_to_client(
        self,
        version_id: str,
        *,
        actor: str,
    ) -> ScopeVersionResponse:
        """Release scope/proposal ONLY when status is explicitly 'approved'."""
        record = self.db.get(ScopeVersionRecord, version_id)
        if record is None:
            raise VersionNotFoundError(f"Scope version '{version_id}' not found.")

        if record.status != ScopeVersionStatus.APPROVED.value:
            self._append_audit(
                project_id=record.project_id,
                version_id=record.version_id,
                event_type="release_blocked_unapproved",
                actor=actor,
                details={"current_status": record.status},
            )
            raise UnapprovedReleaseBlockedError(
                f"Blocked release of '{version_id}': status is '{record.status}', "
                "explicit human approval is required before client release."
            )

        if not record.released_to_client:
            record.released_to_client = True
            record.released_at = utcnow()
            self.db.commit()
            self.db.refresh(record)
            self._append_audit(
                project_id=record.project_id,
                version_id=record.version_id,
                event_type="version_released",
                actor=actor,
                details={"version_number": record.version_number},
            )

        return _to_version_response(record)

    def get_version_history(self, project_id: str) -> ScopeVersionHistoryResponse:
        """Return full immutable version history and audit trail for `project_id`."""
        versions = list(
            self.db.scalars(
                select(ScopeVersionRecord)
                .where(ScopeVersionRecord.project_id == project_id)
                .order_by(ScopeVersionRecord.version_number.asc())
            )
        )
        events = list(
            self.db.scalars(
                select(ScopeAuditEventRecord)
                .where(ScopeAuditEventRecord.project_id == project_id)
                .order_by(ScopeAuditEventRecord.id.asc())
            )
        )
        active = self.get_latest_approved_baseline(project_id)
        return ScopeVersionHistoryResponse(
            project_id=project_id,
            active_approved_version_id=active.version_id if active else None,
            versions=[_to_version_response(v) for v in versions],
            audit_events=[_to_audit_response(e) for e in events],
        )
