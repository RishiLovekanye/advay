"""Typed session state schemas separating messages, structured state, and safety."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from advay.nlp.extractor import AssertionStatus


class StoredMessage(BaseModel):
    """Single privacy-redacted conversation turn persisted in a session."""

    message_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: str = "completed"


class SymptomStateRecord(BaseModel):
    """Structured symptom fact retaining explicit assertion status and provenance."""

    canonical_id: str
    dataset_column: str
    raw_phrase: str
    status: AssertionStatus
    mapping_provenance: str
    ambiguous: bool = False
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ClinicalContextState(BaseModel):
    """Per-session structured context; never treats unknown fields as negative."""

    symptoms: list[SymptomStateRecord] = Field(default_factory=list)
    duration: str | None = None
    severity: str | None = None
    onset: str | None = None
    subject: str | None = None
    additional_checked: bool = False
    description: str = ""
    reported_history: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    unknown_fields: list[str] = Field(
        default_factory=lambda: ["duration", "severity", "medications", "allergies"]
    )


class SafetyState(BaseModel):
    """Deterministic safety screening state attached to a session."""

    screening_status: Literal["pending", "cleared", "escalated"] = "pending"
    escalation_required: bool = False
    matched_categories: list[str] = Field(default_factory=list)


class SessionRecord(BaseModel):
    """Public session representation (never includes owner_token_hash or secrets)."""

    session_id: str
    title: str = "New conversation"
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: Literal["active", "closed"] = "active"
    messages: list[StoredMessage] = Field(default_factory=list)
    clinical_context: ClinicalContextState = Field(default_factory=ClinicalContextState)
    safety_state: SafetyState = Field(default_factory=SafetyState)
    pending_question: str | None = None
