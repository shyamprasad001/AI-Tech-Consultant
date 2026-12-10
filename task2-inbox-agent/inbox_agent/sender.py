"""Controlled simulated outbound email transport with link validation and duplicate-send lock."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import urlsplit

from sqlalchemy import select
from sqlalchemy.orm import Session

from inbox_agent.audit import record_audit_event, redact_email_address, redact_pii_text
from inbox_agent.models import OutboundSendLogRecord
from inbox_agent.schemas import OutboundSendResponse

URL_PATTERN = re.compile(r"(?:https?://|javascript:|data:)[^\s<>\"')]+", re.IGNORECASE)
PLACEHOLDER_PATTERN = re.compile(
    r"(\[(?:INSERT|TODO|TBD|YOUR\s+NAME|LINK|URL|DATE)[^\]]*\]|<\s*(?:TODO|PLACEHOLDER|INSERT)[^>]*>)",
    re.IGNORECASE,
)


class OutboundValidationError(Exception):
    """Raised when an outbound reply contains unsafe links, placeholders, or empty text."""


class DuplicateSendError(Exception):
    """Raised when attempting to send an already-sent review or idempotency key."""


def validate_outbound_reply(reply_text: str) -> None:
    """Validate that an outbound reply is non-empty and free of unsafe links or placeholders."""
    cleaned = reply_text.strip()
    if not cleaned:
        raise OutboundValidationError("Outbound reply text must not be empty.")

    if PLACEHOLDER_PATTERN.search(cleaned):
        raise OutboundValidationError(
            "Outbound reply contains unresolved template placeholders (e.g., [INSERT ...], [TODO])."
        )

    for match in URL_PATTERN.findall(cleaned):
        lowered = match.lower()
        if lowered.startswith(("javascript:", "data:")):
            raise OutboundValidationError(f"Unsafe link scheme detected in reply: {match}")
        parsed = urlsplit(match.rstrip(".,;:"))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or "." not in parsed.netloc:
            raise OutboundValidationError(f"Malformed URL detected in reply: {match}")


class SimulatedEmailTransport:
    """Controlled/mocked outbound email sender logging simulated deliveries with duplicate lock."""

    def __init__(self, db: Session) -> None:
        self.db = db

    async def send(
        self,
        *,
        review_id: str,
        email_id: str,
        idempotency_key: str,
        recipient_email: str,
        subject: str,
        reply_body: str,
        send_mode: str,
        actor: str,
    ) -> OutboundSendResponse:
        """Simulate outbound email delivery after link validation and duplicate-send checks."""
        existing = self.db.scalar(
            select(OutboundSendLogRecord).where(
                (OutboundSendLogRecord.review_id == review_id)
                | (OutboundSendLogRecord.idempotency_key == idempotency_key)
            )
        )
        if existing is not None:
            record_audit_event(
                self.db,
                event_type="duplicate_send_blocked",
                actor=actor,
                review_id=review_id,
                details={
                    "email_id": email_id,
                    "idempotency_key": idempotency_key,
                    "existing_send_id": existing.send_id,
                },
            )
            raise DuplicateSendError(
                f"Duplicate send blocked for review '{review_id}' (idempotency_key={idempotency_key!r})."
            )

        validate_outbound_reply(reply_body)

        body_sha256 = hashlib.sha256(reply_body.encode("utf-8")).hexdigest()
        recipient_redacted = redact_email_address(recipient_email)
        preview_redacted = redact_pii_text(reply_body[:240])

        send_record = OutboundSendLogRecord(
            review_id=review_id,
            email_id=email_id,
            idempotency_key=idempotency_key,
            recipient_redacted=recipient_redacted,
            subject=subject,
            body_sha256=body_sha256,
            body_preview_redacted=preview_redacted,
            transport_mode="simulated",
            send_mode=send_mode,
            validation_passed=True,
        )
        self.db.add(send_record)
        self.db.commit()
        self.db.refresh(send_record)

        record_audit_event(
            self.db,
            event_type="simulated_send",
            actor=actor,
            review_id=review_id,
            details={
                "send_id": send_record.send_id,
                "email_id": email_id,
                "recipient": recipient_redacted,
                "transport_mode": "simulated",
                "send_mode": send_mode,
                "body_sha256": body_sha256,
            },
        )

        return OutboundSendResponse(
            send_id=send_record.send_id,
            review_id=send_record.review_id,
            email_id=send_record.email_id,
            idempotency_key=send_record.idempotency_key,
            recipient_redacted=send_record.recipient_redacted,
            subject=send_record.subject,
            body_sha256=send_record.body_sha256,
            body_preview_redacted=send_record.body_preview_redacted,
            transport_mode=send_record.transport_mode,
            send_mode=send_record.send_mode,
            validation_passed=send_record.validation_passed,
            sent_at=send_record.sent_at,
        )
