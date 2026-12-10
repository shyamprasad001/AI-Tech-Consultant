"""Deterministic 20-consecutive-unedited-draft autonomy rule and high-risk category locks."""

from __future__ import annotations

from sqlalchemy.orm import Session

from inbox_agent.audit import record_audit_event
from inbox_agent.config import InboxAgentSettings, get_settings
from inbox_agent.models import AutonomyStreakRecord, utcnow
from inbox_agent.schemas import (
    AutonomyStatusItem,
    AutonomyStatusResponse,
    EmailCategory,
    RiskLevel,
)

HIGH_RISK_LOCKED_CATEGORIES: frozenset[EmailCategory] = frozenset(
    {
        EmailCategory.REFUND_CANCELLATION,
        EmailCategory.QUOTE_REQUEST,
        EmailCategory.COMPLAINT,
        EmailCategory.PROJECT_REQUEST,
    }
)


class HighRiskAutonomyLockedError(Exception):
    """Raised when attempting to enable autonomy on a mandatory human-review category."""


class AutonomyNotEligibleError(Exception):
    """Raised when attempting to enable autonomy before reaching the 20-draft streak."""


def normalize_reply_for_comparison(text: str) -> str:
    """Normalize line endings and trailing line whitespace deterministically."""
    normalized_lines = [line.rstrip() for line in text.strip().replace("\r\n", "\n").splitlines()]
    return "\n".join(normalized_lines).strip()


def is_draft_unedited(generated_draft: str, final_reply: str) -> bool:
    """Return True only when the final sent reply matches the generated draft verbatim."""
    return normalize_reply_for_comparison(generated_draft) == normalize_reply_for_comparison(
        final_reply
    )


def is_category_high_risk_locked(category: EmailCategory) -> bool:
    """Return True for categories that always require human review regardless of streak."""
    return category in HIGH_RISK_LOCKED_CATEGORIES


class AutonomyPolicyEngine:
    """Tracks per-category unedited streaks, resets, locks, and reversible autonomy."""

    def __init__(
        self,
        db: Session,
        *,
        threshold: int | None = None,
        settings: InboxAgentSettings | None = None,
    ) -> None:
        self.db = db
        cfg = settings or get_settings()
        self.threshold = threshold if threshold is not None else max(1, cfg.autonomy_streak_threshold)

    def ensure_all_categories(self) -> list[AutonomyStreakRecord]:
        """Ensure a streak row exists for every EmailCategory."""
        records: list[AutonomyStreakRecord] = []
        created_any = False
        for cat in EmailCategory:
            rec = self.db.get(AutonomyStreakRecord, cat.value)
            locked = is_category_high_risk_locked(cat)
            if rec is None:
                rec = AutonomyStreakRecord(
                    category=cat.value,
                    consecutive_unedited_count=0,
                    total_approved_as_is=0,
                    total_edited_or_rejected=0,
                    eligible_for_autonomy=False,
                    autonomy_enabled=False,
                    high_risk_locked=locked,
                )
                self.db.add(rec)
                created_any = True
            elif rec.high_risk_locked != locked:
                rec.high_risk_locked = locked
                if locked:
                    rec.eligible_for_autonomy = False
                    rec.autonomy_enabled = False
                created_any = True
            records.append(rec)

        if created_any:
            self.db.commit()
            for rec in records:
                self.db.refresh(rec)
        return records

    def get_or_create_category(self, category: EmailCategory) -> AutonomyStreakRecord:
        self.ensure_all_categories()
        rec = self.db.get(AutonomyStreakRecord, category.value)
        assert rec is not None
        return rec

    def record_outcome(
        self,
        *,
        category: EmailCategory,
        counted_as_unedited: bool,
        actor: str,
        review_id: str,
        reset_reason: str | None = None,
    ) -> AutonomyStreakRecord:
        """Update streak on review completion: increment if unedited, else reset to 0."""
        rec = self.get_or_create_category(category)
        locked = is_category_high_risk_locked(category)
        rec.high_risk_locked = locked

        if counted_as_unedited:
            rec.total_approved_as_is += 1
            rec.consecutive_unedited_count += 1
            if locked:
                rec.eligible_for_autonomy = False
                rec.autonomy_enabled = False
            elif rec.consecutive_unedited_count >= self.threshold:
                rec.eligible_for_autonomy = True
        else:
            previous_streak = rec.consecutive_unedited_count
            rec.total_edited_or_rejected += 1
            rec.consecutive_unedited_count = 0
            rec.eligible_for_autonomy = False
            rec.autonomy_enabled = False
            rec.last_reset_reason = reset_reason or "Human edit, rejection, or escalation"
            if previous_streak > 0 or rec.autonomy_enabled:
                record_audit_event(
                    self.db,
                    event_type="streak_reset",
                    actor=actor,
                    review_id=review_id,
                    category=category.value,
                    details={
                        "previous_streak": previous_streak,
                        "reason": rec.last_reset_reason,
                    },
                )

        rec.updated_at = utcnow()
        self.db.commit()
        self.db.refresh(rec)
        return rec

    def can_auto_send(
        self,
        *,
        category: EmailCategory,
        risk_level: RiskLevel,
        guardrail_flags: list[str],
        knowledge_brain_status: str,
        requires_human_approval: bool,
    ) -> bool:
        """Return True only when all safety locks, eligibility, and opt-in autonomy pass."""
        if is_category_high_risk_locked(category):
            return False
        if risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
            return False
        if guardrail_flags:
            return False
        if knowledge_brain_status in {"unavailable", "insufficient_evidence"}:
            return False
        if requires_human_approval:
            return False

        rec = self.get_or_create_category(category)
        return (
            not rec.high_risk_locked
            and rec.eligible_for_autonomy
            and rec.autonomy_enabled
            and rec.consecutive_unedited_count >= self.threshold
        )

    def toggle_autonomy(
        self,
        *,
        category: EmailCategory,
        enabled: bool,
        actor: str,
        reason: str | None = None,
    ) -> AutonomyStreakRecord:
        """Enable or disable reversible autonomy for an eligible, non-locked category."""
        rec = self.get_or_create_category(category)
        if enabled:
            if rec.high_risk_locked or is_category_high_risk_locked(category):
                raise HighRiskAutonomyLockedError(
                    f"Category '{category.value}' is high-risk locked and always requires human review."
                )
            if not rec.eligible_for_autonomy or rec.consecutive_unedited_count < self.threshold:
                raise AutonomyNotEligibleError(
                    f"Category '{category.value}' has streak {rec.consecutive_unedited_count}/"
                    f"{self.threshold} and is not eligible for autonomy yet."
                )
            rec.autonomy_enabled = True
        else:
            rec.autonomy_enabled = False
            if reason:
                rec.last_reset_reason = reason

        rec.updated_at = utcnow()
        self.db.commit()
        self.db.refresh(rec)
        record_audit_event(
            self.db,
            event_type="autonomy_toggled",
            actor=actor,
            category=category.value,
            details={"enabled": enabled, "reason": reason},
        )
        return rec

    def get_status(self) -> AutonomyStatusResponse:
        records = self.ensure_all_categories()
        return AutonomyStatusResponse(
            threshold=self.threshold,
            categories=[
                AutonomyStatusItem(
                    category=EmailCategory(rec.category),
                    consecutive_unedited_count=rec.consecutive_unedited_count,
                    threshold=self.threshold,
                    total_approved_as_is=rec.total_approved_as_is,
                    total_edited_or_rejected=rec.total_edited_or_rejected,
                    eligible_for_autonomy=rec.eligible_for_autonomy,
                    autonomy_enabled=rec.autonomy_enabled,
                    high_risk_locked=rec.high_risk_locked,
                    last_reset_reason=rec.last_reset_reason,
                    updated_at=rec.updated_at,
                )
                for rec in records
            ],
        )
