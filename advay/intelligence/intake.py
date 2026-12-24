"""Deterministic symptom intake: one pending question at a time, severity first."""

from __future__ import annotations

import re

from pydantic import BaseModel


class NextQuestion(BaseModel):
    id: str
    field: str
    type: str
    question: str
    options: list[dict[str, str]]
    required: bool = True


def _opts(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"value": v, "label": label} for v, label in pairs]


QUESTIONS = {
    "severity": NextQuestion(
        id="symptom_severity", field="severity", type="single_select",
        question="How severe are these symptoms right now?",
        options=_opts(("mild", "Mild – noticeable, but I can carry on"),
                      ("moderate", "Moderate – it disrupts what I do"),
                      ("severe", "Severe – I can barely function"),
                      ("not_sure", "Not sure")),
    ),
    "duration": NextQuestion(
        id="symptom_duration", field="duration", type="single_select",
        question="How long have you had these symptoms, and did they start suddenly or gradually?",
        options=_opts(("today", "Today"), ("1-2 days", "1–2 days"), ("3-7 days", "3–7 days"),
                      ("more than a week", "More than a week"), ("not_sure", "Not sure")),
    ),
    "subject": NextQuestion(
        id="symptom_subject", field="subject", type="single_select",
        question="Are these symptoms happening to you or someone else?",
        options=_opts(("self", "Myself"), ("other", "Someone else")),
    ),
    "additional": NextQuestion(
        id="additional_symptoms", field="additional", type="free_text",
        question="Do you have any other symptoms alongside these? You can type them.",
        options=_opts(("none", "No other symptoms"), ("not_sure", "Not sure")),
        required=False,
    ),
}

_SEVERITY = re.compile(r"\b(mild|moderate|severe)\b", re.I)
_NOT_SEVERITY = re.compile(r"\bnot\s+(?:\w+\s+)?(?:mild|moderate|severe)\b", re.I)
_UNSURE = re.compile(r"\b(not[ _]sure|unsure|don'?t know|no idea)\b", re.I)
_SELF = re.compile(r"\b(i|i'm|i've|my|me|myself)\b", re.I)
_OTHER = re.compile(r"\b(someone else|my (son|daughter|child|baby|mother|father|mom|dad|wife|"
                    r"husband|partner|friend|brother|sister)|he|she)\b", re.I)
_QUICK_DURATION = re.compile(r"\b(today|yesterday|(?:\d+|one|two|three|four|five|six|seven|a few)\s*(?:hour|day|week|month)s?|1-2 days|3-7 days|more than a week|since [\w ]+)",
                             re.I)


def capture(context, message: str, extraction, pending: str | None) -> bool:
    """Fill context fields from a message. Returns True if the pending question was answered."""
    text = message.strip().replace("–", "-")
    unsure = bool(_UNSURE.search(text))

    severity = _SEVERITY.search(text)
    if severity and not _NOT_SEVERITY.search(text):
        context.severity = severity.group(1).lower()
    elif pending == "symptom_severity" and unsure:
        context.severity = "not_sure"

    quick = _QUICK_DURATION.search(text)
    if extraction.duration is None and quick and (pending == "symptom_duration" or not context.duration):
        context.duration = quick.group(1).lower()
    elif pending == "symptom_duration" and unsure:
        context.duration = "not_sure"
    onset = re.search(r"\b(sudden|gradual)(ly)?\b", text, re.I)
    if onset:
        context.onset = onset.group(1).lower()

    if _OTHER.search(text) or (pending == "symptom_subject" and text.lower() == "other"):
        context.subject = "other"
    elif _SELF.search(text) or (pending == "symptom_subject" and text.lower() == "self"):
        context.subject = context.subject or "self"

    if pending == "additional_symptoms":
        if unsure or extraction.entities or re.match(r"^(no|none|nope|nothing)\b", text, re.I):
            context.additional_checked = True
            return True
        return False
    field = {"symptom_severity": "severity", "symptom_duration": "duration",
             "symptom_subject": "subject"}.get(pending or "")
    return bool(field and getattr(context, field))


def next_question(context) -> NextQuestion | None:
    for field in ("severity", "duration", "subject"):
        if not getattr(context, field):
            return QUESTIONS[field]
    return None if context.additional_checked else QUESTIONS["additional"]


def validate_answer(pending: str | None, question_id: str, value: str) -> str:
    """Check a client answer against the server's pending question; return the text to process."""
    question = next((q for q in QUESTIONS.values() if q.id == pending), None)
    if question is None or question_id != pending:
        raise ValueError("That question is no longer pending.")
    if question.type == "single_select" and value not in {o["value"] for o in question.options}:
        raise ValueError("Unsupported answer for this question.")
    return value
