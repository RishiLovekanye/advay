"""Ingestion validators for governance, schema, leakage, and outcome timestamps."""

import pandas as pd

from advay.core import (
    AcuityLabelSchema,
    DataGovernanceError,
    DatasetCard,
    DeteriorationLabelSchema,
    FeatureSchema,
    LeakageError,
    SchemaValidationError,
    TaskType,
    TimestampValidationError,
)

PHI_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "ssn",
        "mrn",
        "full_name",
        "first_name",
        "last_name",
        "dob",
        "date_of_birth",
        "address",
        "phone",
        "email",
    }
)

REQUIRED_IDENTITY_COLUMNS: tuple[str, ...] = ("encounter_id", "patient_id", "index_timestamp")


def validate_governance(
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    allow_real_patient_data: bool = False,
) -> None:
    """Enforce research-prototype data governance and PHI column guards."""
    if not dataset_card.is_synthetic and not allow_real_patient_data:
        raise DataGovernanceError(
            f"Dataset '{dataset_card.dataset_id}' is non-synthetic, but "
            "allow_real_patient_data=False."
        )
    lowered = {c.lower(): c for c in df.columns}
    phi_hits = sorted(lowered[c] for c in PHI_FORBIDDEN_COLUMNS if c in lowered)
    if phi_hits:
        raise DataGovernanceError(f"Forbidden PHI-like columns detected: {phi_hits}")


def _validate_identity_and_features(
    df: pd.DataFrame,
    task: TaskType,
    feature_schema: FeatureSchema,
) -> None:
    if df.empty:
        raise SchemaValidationError("Input dataset is empty.")

    missing_id = [c for c in REQUIRED_IDENTITY_COLUMNS if c not in df.columns]
    if missing_id:
        raise SchemaValidationError(f"Missing required identity columns: {missing_id}")

    if df["encounter_id"].isna().any() or not df["encounter_id"].is_unique:
        raise SchemaValidationError("encounter_id must be non-null and unique per encounter.")

    if df["patient_id"].isna().any():
        raise SchemaValidationError("patient_id must be non-null for patient-level splitting.")

    ts = pd.to_datetime(df["index_timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        raise TimestampValidationError("index_timestamp contains null or unparseable values.")

    forbidden = feature_schema.forbidden_columns_present(task, set(df.columns))
    if forbidden:
        raise LeakageError(
            f"Columns violating '{task}' collection-phase boundary detected: {forbidden}"
        )


def validate_acuity_dataset(
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    feature_schema: FeatureSchema,
    label_schema: AcuityLabelSchema | None = None,
    allow_real_patient_data: bool = False,
) -> None:
    """Validate an encounter dataset for ADVAY ACUITY."""
    validate_governance(df, dataset_card, allow_real_patient_data=allow_real_patient_data)
    schema = label_schema or AcuityLabelSchema()
    schema.assert_dataset_eligible(dataset_card)
    _validate_identity_and_features(df, TaskType.ACUITY, feature_schema)

    if schema.label_column not in df.columns:
        raise SchemaValidationError(f"Missing acuity label column '{schema.label_column}'.")
    labels = df[schema.label_column]
    if labels.isna().any():
        raise SchemaValidationError("Acuity label column contains null values.")
    invalid = set(labels.unique()) - set(schema.allowed_classes)
    if invalid:
        raise SchemaValidationError(f"Invalid acuity label values: {sorted(invalid)}")
    if labels.nunique(dropna=True) < 2:
        raise SchemaValidationError(
            "Acuity dataset contains fewer than 2 classes; single-class training is rejected."
        )


def validate_deterioration_dataset(
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    feature_schema: FeatureSchema,
    label_schema: DeteriorationLabelSchema | None = None,
    allow_real_patient_data: bool = False,
) -> None:
    """Validate an encounter dataset and outcome timestamps for ADVAY DETERIORATION."""
    validate_governance(df, dataset_card, allow_real_patient_data=allow_real_patient_data)
    schema = label_schema or DeteriorationLabelSchema()
    schema.assert_dataset_eligible(dataset_card)
    _validate_identity_and_features(df, TaskType.DETERIORATION, feature_schema)

    for col in (
        schema.label_column,
        schema.outcome_timestamp_column,
        schema.observation_end_column,
    ):
        if col not in df.columns:
            raise SchemaValidationError(f"Missing deterioration contract column '{col}'.")

    labels = df[schema.label_column]
    if labels.isna().any():
        raise SchemaValidationError("Deterioration label column contains null values.")
    invalid = set(labels.unique()) - set(schema.allowed_classes)
    if invalid:
        raise SchemaValidationError(f"Invalid deterioration label values: {sorted(invalid)}")
    if labels.nunique(dropna=True) < 2:
        raise SchemaValidationError(
            "Deterioration dataset contains fewer than 2 classes; "
            "single-class training is rejected."
        )

    index_ts = pd.to_datetime(df["index_timestamp"], utc=True)
    outcome_ts = pd.to_datetime(df[schema.outcome_timestamp_column], utc=True, errors="coerce")
    obs_end_ts = pd.to_datetime(df[schema.observation_end_column], utc=True, errors="coerce")

    pos_mask = labels == 1
    if outcome_ts[pos_mask].isna().any():
        raise TimestampValidationError(
            "Positive deterioration cases must have a verified outcome_timestamp."
        )

    window_delta = pd.Timedelta(hours=schema.window_hours)
    pre_index_leak = pos_mask & (outcome_ts <= index_ts)
    if pre_index_leak.any():
        raise LeakageError(
            f"Detected {int(pre_index_leak.sum())} positive records with "
            "outcome_timestamp <= index_timestamp."
        )

    outside_window = pos_mask & (outcome_ts > index_ts + window_delta)
    if outside_window.any():
        raise TimestampValidationError(
            f"Detected {int(outside_window.sum())} positive records outside "
            f"{schema.window_hours}h window."
        )

    neg_mask = labels == 0
    neg_with_outcome = neg_mask & outcome_ts.notna()
    if neg_with_outcome.any():
        raise TimestampValidationError(
            f"Detected {int(neg_with_outcome.sum())} negative records with a non-null "
            "outcome_timestamp."
        )

    pos_after_obs = pos_mask & obs_end_ts.notna() & (outcome_ts > obs_end_ts)
    if pos_after_obs.any():
        raise TimestampValidationError(
            f"Detected {int(pos_after_obs.sum())} positive records with "
            "outcome_timestamp > observation_end_timestamp."
        )

    if obs_end_ts[neg_mask].isna().any():
        raise TimestampValidationError(
            "Negative deterioration cases must have observation_end_timestamp."
        )
    insufficient_obs = neg_mask & (obs_end_ts < index_ts + window_delta)
    if insufficient_obs.any():
        raise TimestampValidationError(
            f"Detected {int(insufficient_obs.sum())} negative records with "
            f"observation_end < {schema.window_hours}h."
        )

    if "outcome_event_source" in df.columns:
        src = df["outcome_event_source"].fillna("").astype(str).str.strip()
        bad_pos_src = pos_mask & ((src == "") | (src.str.lower() == "none"))
        if bad_pos_src.any():
            raise SchemaValidationError(
                f"Detected {int(bad_pos_src.sum())} positive records missing outcome_event_source."
            )
        bad_neg_src = neg_mask & (src.str.lower() != "none")
        if bad_neg_src.any():
            raise SchemaValidationError(
                f"Detected {int(bad_neg_src.sum())} negative records with non-'none' "
                "outcome_event_source."
            )
