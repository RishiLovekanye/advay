"""Typed contracts for ADVAY Symptom Intelligence and Text Intelligence models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE = (
    "Experimental dataset association scores only — NOT a medical diagnosis, "
    "NOT clinically validated, and NOT calibrated disease probabilities."
)


class CandidateScore(BaseModel):
    """Single candidate label with raw model score."""

    label: str
    score: float
    score_type: Literal["decision_function_softmax_approx", "predict_proba_uncalibrated"]


class MLPredictionEnvelope(BaseModel):
    """Auditable wrapper for independent conversational ML model outputs."""

    model_id: str
    model_name: str
    model_version: str
    task: Literal["symptom_classifier", "text_classifier"]
    input_schema_version: str
    candidate_scores: list[CandidateScore] = Field(default_factory=list)
    is_calibrated: bool = False
    ood_flags: list[str] = Field(default_factory=list)
    evaluation_status: str = "research_baseline_unvalidated"
    limitations: str = EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE
    artifact_sha256: str


class ConversationalModelManifest(BaseModel):
    """Immutable metadata saved alongside each symptom/text classifier artifact."""

    run_id: str
    task: Literal["symptom_classifier", "text_classifier"]
    model_name: str
    model_version: str = "1.0.0"
    dataset_id: str
    dataset_sha256: str
    input_schema_version: str = "1.0.0"
    feature_names: list[str] = Field(default_factory=list)
    class_labels: list[str] = Field(default_factory=list)
    seed: int = 42
    split_strategy: str
    train_count: int
    val_count: int
    test_count: int
    val_selection_metric: str
    val_selection_score: float
    is_calibrated: bool = False
    evaluation_status: str = "research_baseline_unvalidated"
    limitations: str = EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE
    package_versions: dict[str, str] = Field(default_factory=dict)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extra: dict[str, Any] = Field(default_factory=dict)
