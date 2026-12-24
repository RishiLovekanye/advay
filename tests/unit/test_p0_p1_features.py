"""Unit & integrity tests for P0 canonical normalization and P1 baseline/bounds cleaning."""

import numpy as np
import pandas as pd

from advay.core import CollectionPhase, FeatureDtype, FeatureSpec
from advay.ingestion import (
    canonical_schema_for_columns,
    extract_synthea_baseline_history,
    normalize_to_canonical_triage,
)
from advay.preprocessing import build_preprocessor


def test_canonical_triage_normalizes_names_and_fahrenheit() -> None:
    raw = pd.DataFrame(
        {
            "gender": ["F", "M"],
            "temperature": [98.6, 102.2],
            "heartrate": [80.0, 115.0],
            "resprate": [16.0, 24.0],
            "o2sat": [99.0, 92.0],
            "sbp": [120.0, 90.0],
            "dbp": [78.0, 60.0],
            "pain": [2.0, 8.0],
            "chiefcomplaint": ["Cough", "Chest pain"],
        }
    )
    norm = normalize_to_canonical_triage(raw, temperature_unit="F")
    assert "sex_at_birth" in norm.columns
    assert "heart_rate" in norm.columns
    assert "temperature_c" in norm.columns
    assert "temperature" not in norm.columns
    assert np.isclose(norm.loc[0, "temperature_c"], 37.0, atol=0.05)
    assert np.isclose(norm.loc[1, "temperature_c"], 39.0, atol=0.05)

    schema = canonical_schema_for_columns(set(norm.columns))
    assert "temperature_c" in [f.name for f in schema.features]


def test_baseline_history_excludes_same_or_future_records() -> None:
    targets = pd.DataFrame(
        {
            "encounter_id": ["E2"],
            "patient_id": ["P1"],
            "index_timestamp": [pd.Timestamp("2025-06-01T10:00:00Z")],
        }
    )
    all_enc = pd.DataFrame(
        {
            "Id": ["E1", "E2", "E3"],
            "PATIENT": ["P1", "P1", "P1"],
            "START": [
                "2025-05-01T10:00:00Z",  # prior ED
                "2025-06-01T10:00:00Z",  # index itself -> must exclude
                "2025-06-02T10:00:00Z",  # future -> must exclude
            ],
            "ENCOUNTERCLASS": ["emergency", "emergency", "inpatient"],
        }
    )
    conditions = pd.DataFrame(
        {
            "PATIENT": ["P1", "P1"],
            "START": ["2024-01-01T00:00:00Z", "2025-06-01T10:00:00Z"],
        }
    )
    meds = pd.DataFrame(
        {
            "PATIENT": ["P1", "P1", "P1"],
            "START": ["2025-01-01T00:00:00Z", "2024-01-01T00:00:00Z", "2025-07-01T00:00:00Z"],
            "STOP": [None, "2025-02-01T00:00:00Z", None],  # 1 active, 1 stopped, 1 future
        }
    )
    hist = extract_synthea_baseline_history(
        targets, all_enc, conditions=conditions, medications=meds
    )
    assert hist.loc[0, "prior_condition_count"] == 1
    assert hist.loc[0, "prior_active_medication_count"] == 1
    assert hist.loc[0, "prior_ed_encounters_365d"] == 1
    assert hist.loc[0, "prior_inpatient_encounters_365d"] == 0


def test_preprocessor_converts_out_of_bounds_values_to_missing_indicator() -> None:
    specs = [
        FeatureSpec(
            name="heart_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="vitals",
            physical_bounds=(20.0, 260.0),
        )
    ]
    train_df = pd.DataFrame({"heart_rate": [70.0, 80.0, 90.0, np.nan]})
    test_df = pd.DataFrame({"heart_rate": [999.0, 80.0]})  # 999 is implausible

    pre = build_preprocessor(specs)
    pre.fit(train_df)
    transformed = pre.transform(test_df)
    # Column 1 is missing indicator (scaled): row 0 (999.0 -> NaN) > row 1 (80.0)
    assert transformed.shape == (2, 2)
    assert transformed[0, 1] > transformed[1, 1]
