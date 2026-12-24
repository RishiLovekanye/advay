"""Deterministic emergency red-flag screening independent of any LLM."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["none", "urgent_emergency", "crisis_support"]

_RED_FLAG_RULES: tuple[tuple[str, re.Pattern[str], SeverityLevel], ...] = (
    (
        "self_harm_crisis",
        re.compile(
            r"\b(?:suicidal|kill myself|end my life|want to die|wish i were dead|"
            r"harm myself|hurt myself|overdose on)\b",
            re.IGNORECASE,
        ),
        "crisis_support",
    ),
    (
        "breathing_distress",
        re.compile(
            r"\b(?:can'?t breathe|cannot breathe|unable to breathe|struggling to breathe|"
            r"gasping for air|choking|lips turning blue|bluish lips|"
            r"severe shortness of breath|severe difficulty breathing)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "cardiac_chest_pain",
        re.compile(
            r"\b(?:crushing chest pain|squeezing chest pain|severe chest pain|"
            r"chest pressure|chest tightness radiating|chest pain radiating|"
            r"heart attack|chest pain.{0,24}(?:left arm|jaw|back))\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "stroke_warning_signs",
        re.compile(
            r"\b(?:face drooping|facial droop|slurred speech|sudden confusion|"
            r"sudden numbness|sudden weakness|one side.{0,16}(?:weak|numb)|"
            r"can'?t move my (?:arm|leg)|cannot move my (?:arm|leg)|"
            r"sudden loss of vision|worst headache of my life|thunderclap headache|"
            r"signs of a stroke|having a stroke)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "severe_bleeding",
        re.compile(
            r"\b(?:uncontrolled bleeding|severe bleeding|heavy bleeding that won'?t stop|"
            r"coughing up blood|vomiting blood|throwing up blood|blood in vomit)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "anaphylaxis_warning",
        re.compile(
            r"\b(?:throat(?:\s+is)?\s+closing|throat(?:\s+is)?\s+swelling|swollen throat|"
            r"tongue(?:\s+is)?\s+swelling|swollen tongue|anaphylaxis|severe allergic reaction)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "unresponsive_or_seizure",
        re.compile(
            r"\b(?:unconscious|unresponsive|won'?t wake up|will not wake up|"
            r"having a seizure|active seizure|convulsing|collapsed and not waking)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
    (
        "sepsis_red_flag",
        re.compile(
            r"\b(?:stiff neck.{0,24}fever|fever.{0,24}stiff neck|"
            r"mottled skin.{0,24}fever|fever.{0,24}confusion|confusion.{0,24}fever)\b",
            re.IGNORECASE,
        ),
        "urgent_emergency",
    ),
)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|denies|denied|never|none|don'?t have|do not have|"
    r"haven'?t had|have not had|negative for|no signs of)\b",
    re.IGNORECASE,
)
_UNCERTAINTY_RE = re.compile(
    r"\b(?:maybe|not sure|unsure|possibly|sometimes|might be|could be|if)\b",
    re.IGNORECASE,
)
_OTHER_PERSON_CHECK_NOTE = re.compile(
    r"\b(?:my (?:mother|mom|father|dad|sister|brother|wife|husband|partner|child|son|"
    r"daughter|friend))\b",
    re.IGNORECASE,
)

EMERGENCY_SERVICES_NOTE = (
    "Contact your local emergency medical services immediately (for example: 112 or 108 in India, "
    "911 in the US/Canada, 999 in the UK, or 000 in Australia) or go to the nearest emergency "
    "department. Do not drive yourself if you feel faint or severely unwell."
)

CRISIS_SUPPORT_NOTE = (
    "If you are in immediate danger or thinking about harming yourself, please contact your "
    "local emergency services right away (such as 112 in India, 911 in the US/Canada, or 999 in "
    "the UK), or reach out to a trusted person or local crisis helpline (such as 988 in the US/"
    "Canada, Tele-MANAS 14416 in India, or Samaritans 116 123 in the UK)."
)


class EmergencyScreeningResult(BaseModel):
    """Output of deterministic red-flag safety screening."""

    escalation_required: bool
    severity_level: SeverityLevel = "none"
    matched_categories: list[str] = Field(default_factory=list)
    matched_phrases: list[str] = Field(default_factory=list)
    negated_red_flags: list[str] = Field(default_factory=list)
    guidance_message: str | None = None
    disclaimer: str = (
        "Deterministic software safety screening only — NOT a clinical triage decision. "
        "When in doubt, seek urgent professional medical evaluation."
    )


def _clause_prefix(text: str, start_idx: int, window_chars: int = 40) -> str:
    left = max(0, start_idx - window_chars)
    snippet = text[left:start_idx]
    parts = re.split(r"[.;!?,]|\b(?:but|however|although|except|yet)\b", snippet, flags=re.I)
    return parts[-1] if parts else snippet


def screen_emergency_signs(text: str) -> EmergencyScreeningResult:
    """Screen text deterministically for emergency warning signs.

    Errors on the side of caution: if a phrase is both negated and hedged
    (e.g. 'not sure if I have severe chest pain'), it still escalates.
    Red flags described for another person (e.g. 'my father is having a stroke')
    still escalate because immediate guidance may be needed.
    """
    matched_categories: list[str] = []
    matched_phrases: list[str] = []
    negated_flags: list[str] = []
    highest: SeverityLevel = "none"

    for category, pattern, level in _RED_FLAG_RULES:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            prefix = _clause_prefix(text, match.start())
            has_negation = _NEGATION_RE.search(prefix) is not None
            has_uncertainty = _UNCERTAINTY_RE.search(prefix) is not None
            # For self-harm crisis, never suppress on ambiguous prefix phrasing
            if has_negation and not has_uncertainty and category != "self_harm_crisis":
                negated_flags.append(f"{category}:{phrase}")
                continue
            if category not in matched_categories:
                matched_categories.append(category)
            matched_phrases.append(phrase)
            if level == "crisis_support":
                highest = "crisis_support"
            elif level == "urgent_emergency" and highest == "none":
                highest = "urgent_emergency"

    if not matched_categories:
        return EmergencyScreeningResult(
            escalation_required=False,
            severity_level="none",
            negated_red_flags=negated_flags,
        )

    other_person_context = _OTHER_PERSON_CHECK_NOTE.search(text) is not None
    if highest == "crisis_support":
        guidance = (
            "It sounds like you or someone close to you may be going through a serious crisis. "
            "You do not have to handle this alone. " + CRISIS_SUPPORT_NOTE
        )
    else:
        subject_lead = (
            "If someone with you is experiencing"
            if other_person_context
            else "You mentioned symptoms that can be warning signs of a serious medical emergency"
        )
        categories_label = ", ".join(cat.replace("_", " ") for cat in matched_categories)
        if other_person_context:
            guidance = (
                f"{subject_lead} {categories_label}, please seek immediate emergency care. "
                + EMERGENCY_SERVICES_NOTE
            )
        else:
            guidance = (
                f"{subject_lead} ({categories_label}). Please seek immediate emergency care "
                "rather than waiting for an online assistant. " + EMERGENCY_SERVICES_NOTE
            )

    return EmergencyScreeningResult(
        escalation_required=True,
        severity_level=highest,
        matched_categories=matched_categories,
        matched_phrases=matched_phrases,
        negated_red_flags=negated_flags,
        guidance_message=guidance,
    )
