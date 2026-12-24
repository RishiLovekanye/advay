"""Deterministic PII and credential redaction for logs and external API payloads."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s\-]?)?(?:\(\d{3}\)|\d{3})[\s\-]?\d{3}[\s\-]?\d{4}\b"
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(
    r"((?:api_key|token|access_token|secret)=)[^&\s]+",
    re.IGNORECASE,
)


def redact_sensitive_text(text: str) -> tuple[str, list[str]]:
    """Redact common PII and credential patterns while leaving health terms intact."""
    redacted = text
    categories: list[str] = []

    for label, pattern, replacement in (
        ("bearer_token", _BEARER_RE, r"\1[REDACTED_TOKEN]"),
        ("query_secret", _QUERY_SECRET_RE, r"\1[REDACTED]"),
        ("email", _EMAIL_RE, "[REDACTED_EMAIL]"),
        ("ssn", _SSN_RE, "[REDACTED_ID]"),
        ("national_id", _AADHAAR_RE, "[REDACTED_ID]"),
        ("phone", _PHONE_RE, "[REDACTED_PHONE]"),
    ):
        updated, count = pattern.subn(replacement, redacted)
        if count > 0:
            redacted = updated
            categories.append(label)

    return redacted, categories
