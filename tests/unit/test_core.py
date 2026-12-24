"""Unit tests for advay.core configuration, seeding, and feature schemas."""

import numpy as np
import pytest

from advay.core import (
    AdvayConfig,
    CollectionPhase,
    FeatureDtype,
    FeatureSchema,
    FeatureSpec,
    TaskType,
    set_global_seed,
)


def test_feature_schema_filters_allowed_phases() -> None:
    schema = FeatureSchema(
        features=[
            FeatureSpec(
                name="heart_rate",
                dtype=FeatureDtype.NUMERIC,
                collection_phase=CollectionPhase.TRIAGE_INITIAL,
                provenance="triage_vitals",
                unit="bpm",
                physical_bounds=(20.0, 260.0),
            ),
            FeatureSpec(
                name="initial_lactate_flag",
                dtype=FeatureDtype.BOOLEAN,
                collection_phase=CollectionPhase.ASSESSMENT_INITIAL,
                provenance="initial_assessment",
            ),
            FeatureSpec(
                name="hospital_los_hours",
                dtype=FeatureDtype.NUMERIC,
                collection_phase=CollectionPhase.POST_INDEX_FORBIDDEN,
                provenance="discharge_summary",
            ),
        ]
    )

    cols = {"heart_rate", "initial_lactate_flag", "hospital_los_hours"}
    acuity_allowed = [f.name for f in schema.allowed_for_task(TaskType.ACUITY, cols)]
    det_allowed = [f.name for f in schema.allowed_for_task(TaskType.DETERIORATION, cols)]

    assert acuity_allowed == ["heart_rate"]
    assert det_allowed == ["heart_rate", "initial_lactate_flag"]
    assert schema.forbidden_columns_present(TaskType.ACUITY, cols) == [
        "hospital_los_hours",
        "initial_lactate_flag",
    ]
    assert schema.forbidden_columns_present(TaskType.DETERIORATION, cols) == ["hospital_los_hours"]


def test_feature_spec_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="physical_bounds"):
        FeatureSpec(
            name="spo2",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="triage_vitals",
            physical_bounds=(100.0, 50.0),
        )


def test_config_hash_is_deterministic() -> None:
    c1 = AdvayConfig(seed=7)
    c2 = AdvayConfig(seed=7)
    c3 = AdvayConfig(seed=99)
    assert c1.config_hash() == c2.config_hash()
    assert c1.config_hash() != c3.config_hash()


def test_global_seed_reproducibility() -> None:
    set_global_seed(123)
    a = np.random.rand(5)
    set_global_seed(123)
    b = np.random.rand(5)
    assert np.array_equal(a, b)
