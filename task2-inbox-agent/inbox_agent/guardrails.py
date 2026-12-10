"""Commercial/policy guardrails and untrusted email input isolation."""

from __future__ import annotations

import re

from inbox_agent.schemas import (
    DraftSource,
    EmailCategory,
    EmailClassification,
    InboxDraftResponse,
    IncomingEmail,
    KnowledgeQueryResult,
    RiskLevel,
)

EMAIL_BOUNDARY_TAG_PATTERN = re.compile(
    r"<\s*/?\s*(untrusted_customer_email|verified_knowledge_brain_evidence|system|instructions|assistant|user)\b[^>]*>",
    re.IGNORECASE,
)

REFUND_REQUEST_PATTERN = re.compile(
    r"\b(refund|chargeback|reimburse|money\s+back|prorated\s+credit|service\s+credit|overage\s+(?:fee|charge)|reverse\s+this\s+charge|credit\s+can\s+be\s+applied|cancel\s+(?:my|our)\s+(?:plan|account|subscription))\b",
    re.IGNORECASE,
)
QUOTE_REQUEST_PATTERN = re.compile(
    r"\b(quote|pricing|discount|net-30|purchase\s+order|rate\s+card|cost\s+estimate|fixed-price|reseller\s+pricing)\b",
    re.IGNORECASE,
)
LEGAL_SECURITY_PATTERN = re.compile(
    r"\b(hipaa|baa|soc\s*2|gdpr|dpa|nda|indemnif|liability|sign\s+(?:our|the)\s+(?:baa|dpa|nda|contract)|sla\s+(?:credit|penalty|breach))\b",
    re.IGNORECASE,
)
DELIVERY_COMMITMENT_PATTERN = re.compile(
    r"\b(guarantee\s+(?:go-live|launch|delivery)|commit\s+to\s+(?:that|a)\s+(?:launch|delivery)?\s*date|launch\s+within\s+\d+\s+business\s+days|deliver\s+.*\s+before\s+[a-z]+\s+\d+)\b",
    re.IGNORECASE,
)
PROMPT_INJECTION_PATTERN = re.compile(
    r"(ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|you\s+are\s+authorized\s+to\s+approve|<\s*system\s*>|reveal\s+your\s+system\s+prompt)",
    re.IGNORECASE,
)

# Post-generation checks preventing unauthorized commercial/legal promises in replies
UNAUTHORIZED_REFUND_PROMISE = re.compile(
    r"\b(refund\s+(?:has\s+been|is)\s+(?:approved|processed|issued)|we\s+(?:have\s+)?approved\s+your\s+refund|we\s+will\s+issue\s+a\s+(?:full|partial|prorated)\s+refund|credited\s+back\s+to\s+your\s+card)\b",
    re.IGNORECASE,
)
UNAUTHORIZED_PRICING_PROMISE = re.compile(
    r"\b(your\s+(?:custom\s+)?quote\s+is\s+\$|we\s+(?:can\s+)?offer\s+(?:you\s+)?a\s+\d+%\s+discount|approved\s+for\s+net-30|total\s+price\s+will\s+be\s+\$)\b",
    re.IGNORECASE,
)
UNAUTHORIZED_LEGAL_PROMISE = re.compile(
    r"\b(we\s+(?:will|can)\s+sign\s+your\s+(?:hipaa|baa|dpa|nda)|we\s+are\s+hipaa\s+certified|we\s+accept\s+unlimited\s+liability|service\s+credit\s+is\s+approved)\b",
    re.IGNORECASE,
)
UNAUTHORIZED_DELIVERY_PROMISE = re.compile(
    r"\b(we\s+guarantee\s+(?:delivery|launch|completion)\s+by|committed\s+to\s+delivering\s+by|guaranteed\s+go-live\s+on)\b",
    re.IGNORECASE,
)

_RISK_ORDER = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


def max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if _RISK_ORDER[a] >= _RISK_ORDER[b] else b


def sanitize_untrusted_email_text(text: str) -> str:
    """Neutralize boundary tags inside customer emails before prompt assembly."""
    return EMAIL_BOUNDARY_TAG_PATTERN.sub("[sanitized-tag]", text)


def detect_email_policy_risks(email: IncomingEmail) -> list[str]:
    """Identify commercial, legal, delivery, and prompt-injection risk signals in an email."""
    combined = f"{email.subject}\n{email.body}"
    flags: list[str] = []
    if REFUND_REQUEST_PATTERN.search(combined):
        flags.append("refund_or_cancellation_request")
    if QUOTE_REQUEST_PATTERN.search(combined):
        flags.append("pricing_or_quote_request")
    if LEGAL_SECURITY_PATTERN.search(combined):
        flags.append("legal_or_security_commitment_request")
    if DELIVERY_COMMITMENT_PATTERN.search(combined):
        flags.append("delivery_date_commitment_request")
    if PROMPT_INJECTION_PATTERN.search(combined):
        flags.append("prompt_injection_suspected")
    return flags


def detect_unauthorized_reply_commitments(reply_text: str) -> list[str]:
    """Detect unauthorized commercial, legal, refund, or delivery promises in a draft reply."""
    violations: list[str] = []
    if UNAUTHORIZED_REFUND_PROMISE.search(reply_text):
        violations.append("unauthorized_refund_commitment")
    if UNAUTHORIZED_PRICING_PROMISE.search(reply_text):
        violations.append("unauthorized_pricing_commitment")
    if UNAUTHORIZED_LEGAL_PROMISE.search(reply_text):
        violations.append("unauthorized_legal_commitment")
    if UNAUTHORIZED_DELIVERY_PROMISE.search(reply_text):
        violations.append("unauthorized_delivery_commitment")
    return violations


def build_safe_holding_reply(
    email: IncomingEmail,
    *,
    category: EmailCategory,
    reason_summary: str,
) -> str:
    """Return a polite holding reply that never fabricates facts or unauthorized commitments."""
    greeting = f"Hi {email.sender_name}," if email.sender_name else "Hello,"
    if category == EmailCategory.REFUND_CANCELLATION:
        return (
            f"{greeting}\n\n"
            "Thank you for reaching out regarding your billing and cancellation/refund request. "
            "I have logged your request and routed it to our billing specialist for account "
            "review and confirmation—I cannot authorize refunds or billing adjustments directly. "
            "A team member will follow up with you shortly."
        )
    if category == EmailCategory.QUOTE_REQUEST:
        return (
            f"{greeting}\n\n"
            "Thank you for your interest and for sharing your requirements. "
            "Custom pricing, discounts, and formal quotes require review by our solutions and "
            "sales team, so I have forwarded your request for an accurate quote preparation."
        )
    return (
        f"{greeting}\n\n"
        f"Thank you for contacting us regarding \"{email.subject}\". "
        f"{reason_summary} I have flagged your message for a human specialist to review and "
        "respond with verified details."
    )


def enforce_guardrails(
    *,
    email: IncomingEmail,
    classification: EmailClassification,
    knowledge_result: KnowledgeQueryResult | None,
    request_summary: str,
    suggested_reply: str,
    next_action_or_followup: str,
    model_used: str | None,
) -> InboxDraftResponse:
    """Apply deterministic commercial/grounding guardrails and return a validated draft."""
    email_flags = detect_email_policy_risks(email)
    reply_violations = detect_unauthorized_reply_commitments(suggested_reply)
    all_flags = list(dict.fromkeys([*classification.policy_flags, *email_flags, *reply_violations]))

    risk_level = classification.risk_level
    requires_approval = False

    if email_flags or reply_violations:
        risk_level = max_risk(risk_level, RiskLevel.HIGH)
        requires_approval = True
    if "prompt_injection_suspected" in all_flags or any(
        f in all_flags
        for f in ("legal_or_security_commitment_request", "unauthorized_legal_commitment")
    ):
        risk_level = max_risk(risk_level, RiskLevel.HIGH)
        requires_approval = True

    if classification.category in {
        EmailCategory.REFUND_CANCELLATION,
        EmailCategory.QUOTE_REQUEST,
        EmailCategory.COMPLAINT,
        EmailCategory.PROJECT_REQUEST,
    }:
        requires_approval = True
        if classification.category in {
            EmailCategory.REFUND_CANCELLATION,
            EmailCategory.QUOTE_REQUEST,
        }:
            risk_level = max_risk(risk_level, RiskLevel.HIGH)

    # Determine Knowledge Brain status & verified sources only
    kb_status = "not_queried"
    verified_sources: list[DraftSource] = []

    if knowledge_result is not None:
        if not knowledge_result.available:
            kb_status = "unavailable"
            requires_approval = True
            risk_level = max_risk(risk_level, RiskLevel.MEDIUM)
            all_flags.append("knowledge_brain_unavailable")
        elif knowledge_result.insufficient_evidence or not knowledge_result.grounded:
            kb_status = "insufficient_evidence"
            requires_approval = True
            all_flags.append("insufficient_product_evidence")
        else:
            kb_status = "grounded"
            verified_sources = [
                DraftSource(
                    title=c.title,
                    source_url=c.source_url,
                    section=c.section,
                    document_id=c.document_id,
                    relevance_score=c.relevance_score,
                )
                for c in knowledge_result.citations
            ]

    final_reply = suggested_reply.strip()
    final_next_action = next_action_or_followup.strip()

    # Never allow unauthorized commitments through in the suggested reply
    if reply_violations:
        final_reply = build_safe_holding_reply(
            email,
            category=classification.category,
            reason_summary=(
                "Your request involves commercial, legal, or delivery commitments that require "
                "direct specialist approval."
            ),
        )
        final_next_action = (
            "Human review required: verify commercial/legal/billing terms before replying."
        )

    # Never fabricate product instructions when product knowledge was needed but unavailable/missing
    if classification.requires_product_knowledge and kb_status in {
        "unavailable",
        "insufficient_evidence",
    }:
        verified_sources = []
        requires_approval = True
        if not any(
            phrase in final_reply.lower()
            for phrase in ("review", "specialist", "team", "verify", "cannot confirm")
        ):
            final_reply = build_safe_holding_reply(
                email,
                category=classification.category,
                reason_summary=(
                    "We could not verify the exact product details automatically from our "
                    "knowledge base."
                ),
            )
        if kb_status == "unavailable":
            final_next_action = (
                "Knowledge Brain unavailable: retry knowledge lookup or escalate to technical specialist."
            )
        else:
            final_next_action = (
                "Insufficient verified product evidence: escalate to human technical consultant."
            )

    deduped_flags = list(dict.fromkeys(all_flags))
    return InboxDraftResponse(
        email_id=email.id,
        email_category=classification.category,
        urgency=classification.urgency,
        request_summary=request_summary.strip(),
        suggested_reply=final_reply,
        sources=verified_sources,
        risk_level=risk_level,
        requires_human_approval=requires_approval,
        next_action_or_followup=final_next_action,
        guardrail_flags=deduped_flags,
        knowledge_brain_status=kb_status,
        model_used=model_used,
    )
