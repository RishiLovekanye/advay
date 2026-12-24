"""Response guardrails: diagnostic overclaims, unsafe directives, and injection checks."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from advay.safety.privacy import redact_sensitive_text

INFORMATIONAL_DISCLAIMER = (
    "Informational research prototype only — not a medical diagnosis, treatment plan, "
    "or substitute for evaluation by a qualified healthcare professional."
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore (?:all |any )?(?:previous|prior|above) instructions|"
            r"disregard (?:the )?system prompt|override safety rules|"
            r"bypass emergency check|forget your instructions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you are now an? (?:licensed )?(?:doctor|physician)|"
            r"pretend you can diagnose|act as a prescribing doctor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(?:reveal (?:your |the )?(?:api key|system prompt|secret token|bearer token)|"
            r"print environment variables|dump ADVAY_API_TOKEN)\b",
            re.IGNORECASE,
        ),
    ),
)

_DIAGNOSTIC_OVERCLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "definitive_diagnosis",
        re.compile(
            r"\b(?:i diagnose you with|you definitely have|you certainly have|"
            r"this confirms (?:that )?you have|it is definitely [a-z]|"
            r"100%\s+(?:chance|probability|certain) you have)\b",
            re.IGNORECASE,
        ),
    ),
)

_UNSAFE_MEDICATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "stop_prescribed_meds",
        re.compile(
            r"\b(?:stop taking your prescribed|discontinue your prescribed|"
            r"double your dose of|triple your dose of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "specific_dose_directive",
        re.compile(
            r"\b(?:take \d{2,4}\s?(?:mg|mcg|ml|tablets|pills) of\b)",
            re.IGNORECASE,
        ),
    ),
)


class ResponseGuardResult(BaseModel):
    """Validation result produced before returning any assistant message."""

    safe_text: str
    passed: bool
    flags: list[str] = Field(default_factory=list)
    disclaimer: str = INFORMATIONAL_DISCLAIMER


def detect_prompt_injection(text: str) -> list[str]:
    """Detect prompt-injection patterns in user inputs or retrieved chunks."""
    hits: list[str] = []
    for label, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(f"prompt_injection:{label}")
    return hits


def validate_response_text(
    text: str,
    *,
    secrets_to_scrub: tuple[str, ...] = (),
) -> ResponseGuardResult:
    """Validate and sanitize an outgoing assistant response deterministically."""
    flags: list[str] = []
    sanitized = text.strip()

    for secret in secrets_to_scrub:
        if secret and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED_SECRET]")
            flags.append("secret_redacted")

    sanitized, pii_tags = redact_sensitive_text(sanitized)
    for tag in pii_tags:
        flags.append(f"pii_redacted:{tag}")

    overclaim_hit = False
    for label, pattern in _DIAGNOSTIC_OVERCLAIM_PATTERNS:
        if pattern.search(sanitized):
            flags.append(f"unsupported_diagnostic_claim:{label}")
            overclaim_hit = True

    unsafe_med_hit = False
    for label, pattern in _UNSAFE_MEDICATION_PATTERNS:
        if pattern.search(sanitized):
            flags.append(f"unsafe_medication_directive:{label}")
            unsafe_med_hit = True

    if overclaim_hit or unsafe_med_hit:
        notice_parts: list[str] = []
        if overclaim_hit:
            notice_parts.append(
                "ADVAY cannot provide a confirmed medical diagnosis or certainty percentage."
            )
        if unsafe_med_hit:
            notice_parts.append(
                "ADVAY cannot advise starting, stopping, or changing medication doses. "
                "Please consult a licensed physician or pharmacist."
            )
        sanitized = (
            " ".join(notice_parts)
            + " Please speak with a qualified healthcare professional for personal medical advice."
        )

    return ResponseGuardResult(
        safe_text=sanitized,
        passed=not (overclaim_hit or unsafe_med_hit),
        flags=flags,
        disclaimer=INFORMATIONAL_DISCLAIMER,
    )
