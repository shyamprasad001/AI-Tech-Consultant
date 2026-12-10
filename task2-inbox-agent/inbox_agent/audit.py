"""PII redaction and structured audit logging utilities."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy.orm import Session

from inbox_agent.models import AuditLogRecord
from inbox_agent.observability import get_current_request_id

EMAIL_PII_PATTERN = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
PHONE_PII_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
TOKEN_PII_PATTERN = re.compile(r"\b(?:sk-ant-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]{10,})\b", re.I)
CARD_PII_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def redact_email_address(email: str) -> str:
    """Mask local part of an email address while keeping the domain visible."""
    cleaned = email.strip()
    if "@" not in cleaned:
        return "[redacted-email]"
    local, domain = cleaned.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


def redact_pii_text(text: str) -> str:
    """Redact emails, phone numbers, API tokens, and card-like numbers from text."""
    masked = TOKEN_PII_PATTERN.sub("[REDACTED_SECRET]", text)
    masked = EMAIL_PII_PATTERN.sub(lambda m: f"{m.group(1)}***{m.group(3)}", masked)
    masked = CARD_PII_PATTERN.sub("[REDACTED_NUMBER]", masked)
    masked = PHONE_PII_PATTERN.sub("[REDACTED_PHONE]", masked)
    return masked


def redact_pii_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact PII strings inside an audit dictionary."""
    redacted: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            redacted[key] = redact_pii_text(value)
        elif isinstance(value, list):
            redacted[key] = [
                redact_pii_text(v) if isinstance(v, str) else v for v in value
            ]
        elif isinstance(value, dict):
            redacted[key] = redact_pii_mapping(value)
        else:
            redacted[key] = value
    return redacted


def record_audit_event(
    db: Session,
    *,
    event_type: str,
    actor: str,
    details: dict[str, Any],
    review_id: str | None = None,
    category: str | None = None,
    redact: bool = True,
) -> AuditLogRecord:
    """Persist an audit event with PII redaction enabled by default."""
    safe_actor = redact_pii_text(actor) if redact else actor
    enriched_details = dict(details)
    req_id = get_current_request_id()
    if req_id and "request_id" not in enriched_details:
        enriched_details["request_id"] = req_id
    safe_details = redact_pii_mapping(enriched_details) if redact else enriched_details
    entry = AuditLogRecord(
        event_type=event_type,
        review_id=review_id,
        category=category,
        actor=safe_actor,
        details_redacted=safe_details,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
