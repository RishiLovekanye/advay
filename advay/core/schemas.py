"""Data contracts, feature schemas, dataset cards, and independent label schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from advay.core.exceptions import SchemaValidationError
from advay.core.types import CollectionPhase, FeatureDtype, OutcomeValidationStatus, TaskType

ALLOWED_PHASES_BY_TASK: dict[TaskType, frozenset[CollectionPhase]] = {
    TaskType.ACUITY: frozenset(
        {CollectionPhase.TRIAGE_INITIAL, CollectionPhase.DEMOGRAPHICS_STATIC}
    ),
    TaskType.DETERIORATION: frozenset(
        {
            CollectionPhase.TRIAGE_INITIAL,
            CollectionPhase.ASSESSMENT_INITIAL,
            CollectionPhase.DEMOGRAPHICS_STATIC,
        }
    ),
}


class FeatureSpec(BaseModel):
    """Specification and provenance metadata for a single input feature."""

    name: str = Field(min_length=1)
    dtype: FeatureDtype
    collection_phase: CollectionPhase
    provenance: str = Field(min_length=1, description="Originating source or clinical field.")
    unit: str | None = None
    physical_bounds: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Plausible measurement bounds for data-quality flagging, not clinical thresholds."
        ),
    )
    required_in_all_datasets: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FeatureSpec":
        if self.physical_bounds is not None:
            low, high = self.physical_bounds
            if low >= high:
                raise ValueError(f"physical_bounds must satisfy low < high for '{self.name}'.")
        return self


class FeatureSchema(BaseModel):
    """Typed registry of features for a dataset or task."""

    schema_version: str = "1.0.0"
    features: list[FeatureSpec]

    @model_validator(mode="after")
    def _validate_unique_names(self) -> "FeatureSchema":
        names = [f.name for f in self.features]
        if len(names) != len(set(names)):
            raise ValueError("FeatureSchema contains duplicate feature names.")
        return self

    def by_name(self) -> dict[str, FeatureSpec]:
        return {f.name: f for f in self.features}

    def allowed_for_task(self, task: TaskType, available_columns: set[str]) -> list[FeatureSpec]:
        """Return declared features that are both present in the dataset and allowed for `task`."""
        allowed_phases = ALLOWED_PHASES_BY_TASK[task]
        return [
            f
            for f in self.features
            if f.name in available_columns and f.collection_phase in allowed_phases
        ]

    def forbidden_columns_present(self, task: TaskType, columns: set[str]) -> list[str]:
        """Return any present columns whose collection phase violates `task` boundaries."""
        allowed_phases = ALLOWED_PHASES_BY_TASK[task]
        return sorted(
            f.name
            for f in self.features
            if f.name in columns and f.collection_phase not in allowed_phases
        )


class DatasetCard(BaseModel):
    """Governance, licensing, and provenance record for a dataset."""

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    is_synthetic: bool
    license_name: str = Field(min_length=1)
    documentation_uri: str = Field(min_length=1)
    supports_five_level_esi: bool = False
    supports_24h_deterioration: bool = False
    outcome_validation_status: OutcomeValidationStatus = (
        OutcomeValidationStatus.SYNTHETIC_PROXY
    )
    notes: str = ""


class AcuityLabelSchema(BaseModel):
    """Independent 5-level ESI-style multiclass label contract for ADVAY ACUITY."""

    task: Literal[TaskType.ACUITY] = TaskType.ACUITY
    label_column: str = "acuity_level"
    allowed_classes: tuple[int, ...] = (1, 2, 3, 4, 5)
    schema_description: str = (
        "Recorded 5-level emergency department acuity (1=highest, 5=lowest). "
        "Requires a properly licensed, documented dataset supporting 5-level ESI."
    )

    def assert_dataset_eligible(self, dataset_card: DatasetCard) -> None:
        """Ensure the dataset is licensed and documented to support 5-level ESI labels."""
        if not dataset_card.supports_five_level_esi:
            raise SchemaValidationError(
                f"Dataset '{dataset_card.dataset_id}' does not declare 5-level ESI support."
            )
        if not dataset_card.license_name.strip():
            raise SchemaValidationError("DatasetCard must declare a non-empty license_name.")


class DeteriorationLabelSchema(BaseModel):
    """Independent 24-hour binary composite outcome contract for ADVAY DETERIORATION."""

    task: Literal[TaskType.DETERIORATION] = TaskType.DETERIORATION
    label_column: str = "deterioration_24h"
    outcome_timestamp_column: str = "outcome_timestamp"
    observation_end_column: str = "observation_end_timestamp"
    window_hours: float = Field(default=24.0, gt=0.0)
    allowed_classes: tuple[int, int] = (0, 1)
    schema_description: str = (
        "Separately defined 24-hour experimental composite adverse outcome. "
        "Positive events require outcome_timestamp in (index_timestamp, index_timestamp + 24h]."
    )

    def assert_dataset_eligible(self, dataset_card: DatasetCard) -> None:
        """Ensure the dataset documents verified 24-hour deterioration outcomes."""
        if not dataset_card.supports_24h_deterioration:
            raise SchemaValidationError(
                f"Dataset '{dataset_card.dataset_id}' does not declare 24h deterioration support."
            )


class EncounterIdentity(BaseModel):
    """Minimal observation-unit contract for a single patient encounter."""

    encounter_id: str = Field(min_length=1)
    patient_id: str = Field(min_length=1)
    index_timestamp: datetime
