"""Deterministic symptom extraction, negation, assertion status, and duration parser."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from advay.nlp.vocabulary import CanonicalSymptomVocabulary

AssertionStatus = Literal["present", "denied", "historical", "hypothetical", "other_person"]

_NEGATION_PREFIX = re.compile(
    r"\b(?:no|not|without|denies|denied|never|none|haven't had|have not had|"
    r"don't have|do not have|doesn't have|does not have|negative for|ruled out)\b",
    re.IGNORECASE,
)
_HISTORICAL_PREFIX = re.compile(
    r"\b(?:used to have|previously had|history of|years ago|months ago|in the past|"
    r"had .{0,20} last (?:year|month)|recovered from)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_PREFIX = re.compile(
    r"\b(?:if i (?:get|have|develop)|what if|could it be|worried about getting|"
    r"in case of|would .* cause)\b",
    re.IGNORECASE,
)
_OTHER_PERSON_PREFIX = re.compile(
    r"\b(?:my (?:mother|mom|father|dad|sister|brother|wife|husband|partner|child|son|"
    r"daughter|friend|grandmother|grandfather)|he has|she has|they have)\b",
    re.IGNORECASE,
)

_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_DURATION_PATTERN = re.compile(
    r"\b(?:for (?:the past |the last )?|since |past |last )"
    r"(?P<expr>(?:yesterday|today|this morning|a few days|a few weeks|few days|few weeks|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|an|a)\s+"
    r"(?:hour|hours|day|days|week|weeks|month|months)))\b",
    re.IGNORECASE,
)


class SymptomEntity(BaseModel):
    """Extracted symptom mention with assertion status and mapping provenance."""

    raw_phrase: str
    canonical_id: str
    dataset_column: str
    status: AssertionStatus
    char_start: int
    char_end: int
    mapping_provenance: str
    ambiguous: bool = False
    ambiguity_note: str | None = None


class DurationExtraction(BaseModel):
    """Parsed duration expression if unambiguously stated."""

    raw_text: str
    estimated_days: float | None = None


class SymptomExtractionResult(BaseModel):
    """Structured NLP output produced from a user message."""

    raw_text: str
    cleaned_text: str
    entities: list[SymptomEntity] = Field(default_factory=list)
    duration: DurationExtraction | None = None

    def present_columns(self) -> list[str]:
        """Unique dataset column names strictly marked `present`."""
        seen: set[str] = set()
        out: list[str] = []
        for ent in self.entities:
            if ent.status == "present" and ent.dataset_column not in seen:
                seen.add(ent.dataset_column)
                out.append(ent.dataset_column)
        return out

    def denied_columns(self) -> list[str]:
        """Unique dataset column names explicitly marked `denied`."""
        seen: set[str] = set()
        out: list[str] = []
        for ent in self.entities:
            if ent.status == "denied" and ent.dataset_column not in seen:
                seen.add(ent.dataset_column)
                out.append(ent.dataset_column)
        return out

    def to_binary_vector(self, feature_columns: list[str]) -> dict[str, int]:
        """Convert ONLY `present` symptoms into a binary vector; denied/other remain 0."""
        present = set(self.present_columns())
        return {col: (1 if col in present else 0) for col in feature_columns}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _clause_prefix(text: str, start_idx: int, window_chars: int = 48) -> str:
    """Return text immediately preceding a match, stopping at clause boundaries."""
    left = max(0, start_idx - window_chars)
    snippet = text[left:start_idx]
    # Split on strong clause boundaries (but/however/although/periods/commas/semicolons)
    parts = re.split(r"[.;!?,]|\b(?:but|however|although|except|yet)\b", snippet, flags=re.I)
    return parts[-1] if parts else snippet


def _classify_status(prefix: str) -> AssertionStatus:
    if _OTHER_PERSON_PREFIX.search(prefix):
        return "other_person"
    if _HYPOTHETICAL_PREFIX.search(prefix):
        return "hypothetical"
    if _NEGATION_PREFIX.search(prefix):
        return "denied"
    if _HISTORICAL_PREFIX.search(prefix):
        return "historical"
    return "present"


def extract_duration(text: str) -> DurationExtraction | None:
    """Extract the first recognizable symptom duration expression."""
    match = _DURATION_PATTERN.search(text)
    if match is None:
        return None
    expr = match.group("expr").strip().lower()
    if expr in ("today", "this morning"):
        return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=0.5)
    if expr == "yesterday":
        return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=1.0)
    if "few" in expr:
        return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=None)

    parts = expr.split()
    if len(parts) == 2:
        num_token, unit = parts
        qty = float(_WORD_NUMBERS[num_token]) if num_token in _WORD_NUMBERS else float(num_token)
        if unit.startswith("hour"):
            return DurationExtraction(
                raw_text=match.group(0).strip(), estimated_days=round(qty / 24.0, 2)
            )
        if unit.startswith("day"):
            return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=qty)
        if unit.startswith("week"):
            return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=qty * 7.0)
        if unit.startswith("month"):
            return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=qty * 30.0)
    return DurationExtraction(raw_text=match.group(0).strip(), estimated_days=None)


class SymptomExtractor:
    """Rule-based canonical symptom extractor with assertion and duration parsing."""

    def __init__(self, vocabulary: CanonicalSymptomVocabulary) -> None:
        self.vocabulary = vocabulary
        # Precompile word-boundary regexes sorted longest-first
        escaped = [re.escape(p) for p in vocabulary.ordered_phrases]
        self._pattern = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)

    def extract(self, text: str) -> SymptomExtractionResult:
        """Extract structured symptom entities and duration from user text."""
        cleaned = _clean_text(text)
        entities: list[SymptomEntity] = []
        occupied: list[tuple[int, int]] = []

        for match in self._pattern.finditer(cleaned):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            raw_phrase = match.group(0)
            entry = self.vocabulary.lookup(raw_phrase)
            if entry is None:
                continue
            prefix = _clause_prefix(cleaned, start)
            status = _classify_status(prefix)
            entities.append(
                SymptomEntity(
                    raw_phrase=raw_phrase,
                    canonical_id=entry.canonical_id,
                    dataset_column=entry.dataset_column,
                    status=status,
                    char_start=start,
                    char_end=end,
                    mapping_provenance=entry.mapping_provenance,
                    ambiguous=entry.ambiguous,
                    ambiguity_note=entry.ambiguity_note,
                )
            )
            occupied.append((start, end))

        return SymptomExtractionResult(
            raw_text=text,
            cleaned_text=cleaned,
            entities=entities,
            duration=extract_duration(cleaned),
        )
