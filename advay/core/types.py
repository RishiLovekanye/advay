"""Core enumerations and shared type definitions."""

from enum import StrEnum


class TaskType(StrEnum):
    """Supported independent prediction systems."""

    ACUITY = "acuity"
    DETERIORATION = "deterioration"


class CollectionPhase(StrEnum):
    """Clinical workflow phase at which a feature is observed."""

    TRIAGE_INITIAL = "triage_initial"
    ASSESSMENT_INITIAL = "assessment_initial"
    DEMOGRAPHICS_STATIC = "demographics_static"
    POST_INDEX_FORBIDDEN = "post_index_forbidden"


class FeatureDtype(StrEnum):
    """Supported feature data types."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


class SplitStrategy(StrEnum):
    """Dataset splitting strategies preserving patient/temporal integrity."""

    PATIENT_GROUP = "patient_group"
    TEMPORAL = "temporal"


class OutcomeValidationStatus(StrEnum):
    """Epistemic status of a dataset's target labels."""

    SYNTHETIC_PROXY = "synthetic_proxy"
    ENGINEERED_UNVALIDATED = "engineered_unvalidated"
    CLINICALLY_VALIDATED = "clinically_validated"
