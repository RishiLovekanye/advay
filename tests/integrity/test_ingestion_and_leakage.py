"""Data integrity, governance, and leakage prevention tests for advay.ingestion."""

import pandas as pd
import pytest

from advay.core import (
    CollectionPhase,
    DataGovernanceError,
    FeatureDtype,
    FeatureSpec,
    LeakageError,
    SchemaValidationError,
    SplitStrategy,
    TimestampValidationError,
)
from advay.ingestion import (
    generate_synthetic_acuity_dataset,
    generate_synthetic_deterioration_dataset,
    split_dataset,
    validate_acuity_dataset,
    validate_deterioration_dataset,
)


def test_acuity_synthetic_dataset_validates_and_preserves_missingness() -> None:
    df, card, schema = generate_synthetic_acuity_dataset(n_encounters=300, seed=42)
    validate_acuity_dataset(df, card, schema)
    assert df["spo2_pct"].isna().sum() > 0


def test_deterioration_synthetic_dataset_validates_timestamps() -> None:
    df, card, schema = generate_synthetic_deterioration_dataset(n_encounters=300, seed=42)
    validate_deterioration_dataset(df, card, schema)


def test_governance_rejects_real_data_and_phi_columns() -> None:
    df, card, schema = generate_synthetic_acuity_dataset(n_encounters=50, seed=1)
    real_card = card.model_copy(update={"is_synthetic": False})
    with pytest.raises(DataGovernanceError, match="non-synthetic"):
        validate_acuity_dataset(df, real_card, schema, allow_real_patient_data=False)

    df_phi = df.copy()
    df_phi["mrn"] = "12345"
    with pytest.raises(DataGovernanceError, match="PHI"):
        validate_acuity_dataset(df_phi, card, schema)


def test_rejects_post_index_leakage_columns() -> None:
    df, card, schema = generate_synthetic_acuity_dataset(n_encounters=50, seed=2)
    schema_with_post = schema.model_copy(
        update={
            "features": [
                *schema.features,
                FeatureSpec(
                    name="icu_transfer_flag",
                    dtype=FeatureDtype.BOOLEAN,
                    collection_phase=CollectionPhase.POST_INDEX_FORBIDDEN,
                    provenance="post_triage",
                ),
            ]
        }
    )
    df["icu_transfer_flag"] = False
    with pytest.raises(LeakageError, match="collection-phase boundary"):
        validate_acuity_dataset(df, card, schema_with_post)


def test_deterioration_rejects_pre_index_outcome_and_short_observation() -> None:
    df, card, schema = generate_synthetic_deterioration_dataset(n_encounters=80, seed=3)
    pos_idx = df.index[df["deterioration_24h"] == 1][0]
    bad_df = df.copy()
    bad_df.loc[pos_idx, "outcome_timestamp"] = pd.to_datetime(
        bad_df.loc[pos_idx, "index_timestamp"], utc=True
    ) - pd.Timedelta(minutes=10)
    with pytest.raises(LeakageError, match="outcome_timestamp <= index_timestamp"):
        validate_deterioration_dataset(bad_df, card, schema)

    neg_idx = df.index[df["deterioration_24h"] == 0][0]
    short_df = df.copy()
    short_df.loc[neg_idx, "observation_end_timestamp"] = pd.to_datetime(
        short_df.loc[neg_idx, "index_timestamp"], utc=True
    ) + pd.Timedelta(hours=6)
    with pytest.raises(TimestampValidationError, match="observation_end < 24.0h"):
        validate_deterioration_dataset(short_df, card, schema)


def test_patient_group_and_temporal_splits_have_zero_patient_overlap() -> None:
    df, _, _ = generate_synthetic_acuity_dataset(n_encounters=400, seed=7)

    group_splits = split_dataset(df, strategy=SplitStrategy.PATIENT_GROUP, seed=7)
    group_splits.assert_no_patient_overlap()

    temporal_splits = split_dataset(df, strategy=SplitStrategy.TEMPORAL, seed=7)
    temporal_splits.assert_no_patient_overlap()
    assert (
        pd.to_datetime(temporal_splits.train["index_timestamp"], utc=True).max()
        <= pd.to_datetime(temporal_splits.val["index_timestamp"], utc=True).min()
    )
    assert (
        pd.to_datetime(temporal_splits.val["index_timestamp"], utc=True).max()
        <= pd.to_datetime(temporal_splits.test["index_timestamp"], utc=True).min()
    )


def test_supports_datasets_without_optional_symptom_or_history_fields() -> None:
    df, card, schema = generate_synthetic_acuity_dataset(
        n_encounters=100, seed=11, include_symptoms=False, include_history=False
    )
    validate_acuity_dataset(df, card, schema)
    assert "pain_score" not in df.columns
    assert "hx_cardiovascular" not in df.columns


def test_rejects_single_class_and_contradictory_deterioration_labels() -> None:
    ac_df, ac_card, ac_schema = generate_synthetic_acuity_dataset(n_encounters=60, seed=5)
    single_ac = ac_df.copy()
    single_ac["acuity_level"] = 3
    with pytest.raises(SchemaValidationError, match="fewer than 2 classes"):
        validate_acuity_dataset(single_ac, ac_card, ac_schema)

    det_df, det_card, det_schema = generate_synthetic_deterioration_dataset(n_encounters=80, seed=6)
    single_det = det_df.copy()
    single_det["deterioration_24h"] = 0
    single_det["outcome_timestamp"] = pd.NaT
    if "outcome_event_source" in single_det.columns:
        single_det["outcome_event_source"] = "none"
    with pytest.raises(SchemaValidationError, match="fewer than 2 classes"):
        validate_deterioration_dataset(single_det, det_card, det_schema)

    # Negative label with non-null outcome_timestamp
    neg_idx = det_df.index[det_df["deterioration_24h"] == 0][0]
    bad_neg = det_df.copy()
    bad_neg.loc[neg_idx, "outcome_timestamp"] = pd.to_datetime(
        bad_neg.loc[neg_idx, "index_timestamp"], utc=True
    ) + pd.Timedelta(hours=2)
    with pytest.raises(TimestampValidationError, match="outcome_timestamp"):
        validate_deterioration_dataset(bad_neg, det_card, det_schema)

    # Positive event occurring after observation_end_timestamp (within 24h window)
    pos_idx = det_df.index[det_df["deterioration_24h"] == 1][0]
    bad_pos = det_df.copy()
    bad_pos.loc[pos_idx, "observation_end_timestamp"] = pd.to_datetime(
        bad_pos.loc[pos_idx, "index_timestamp"], utc=True
    ) + pd.Timedelta(hours=2)
    bad_pos.loc[pos_idx, "outcome_timestamp"] = pd.to_datetime(
        bad_pos.loc[pos_idx, "index_timestamp"], utc=True
    ) + pd.Timedelta(hours=3)
    with pytest.raises(TimestampValidationError, match="observation_end_timestamp"):
        validate_deterioration_dataset(bad_pos, det_card, det_schema)

    # Invalid outcome_event_source on positive row
    if "outcome_event_source" in det_df.columns:
        bad_src = det_df.copy()
        bad_src.loc[pos_idx, "outcome_event_source"] = "none"
        with pytest.raises(SchemaValidationError, match="outcome_event_source"):
            validate_deterioration_dataset(bad_src, det_card, det_schema)

    temporal_splits = split_dataset(det_df, strategy=SplitStrategy.TEMPORAL, seed=6)
    assert temporal_splits.dropped_count >= 0
