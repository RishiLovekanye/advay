"""Canonical triage feature and unit normalization layer (P0).

Aligns dataset-specific column names and measurement units (e.g., Fahrenheit
to Celsius) across Synthea, MIMIC-IV-ED, MIETIC, and eICU without silently
pooling incompatible units.
"""

from typing import Literal

import pandas as pd

from advay.core import CollectionPhase, FeatureDtype, FeatureSchema, FeatureSpec

CANONICAL_TRIAGE_RENAMES: dict[str, str] = {
    "gender": "sex_at_birth",
    "heartrate": "heart_rate",
    "resprate": "respiratory_rate",
    "o2sat": "spo2_pct",
    "sbp": "systolic_bp",
    "dbp": "diastolic_bp",
    "pain": "pain_score",
    "chiefcomplaint": "chief_complaint",
}

CANONICAL_TRIAGE_SCHEMA = FeatureSchema(
    features=[
        FeatureSpec(
            name="age_years",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="canonical.demographics.age_years",
            unit="years",
            physical_bounds=(0.0, 120.0),
        ),
        FeatureSpec(
            name="sex_at_birth",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="canonical.demographics.sex_at_birth",
        ),
        FeatureSpec(
            name="temperature_c",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.temperature_c",
            unit="C",
            physical_bounds=(25.0, 45.0),
        ),
        FeatureSpec(
            name="heart_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.heart_rate",
            unit="bpm",
            physical_bounds=(20.0, 260.0),
        ),
        FeatureSpec(
            name="respiratory_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.respiratory_rate",
            unit="breaths/min",
            physical_bounds=(4.0, 60.0),
        ),
        FeatureSpec(
            name="spo2_pct",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.spo2_pct",
            unit="%",
            physical_bounds=(50.0, 100.0),
        ),
        FeatureSpec(
            name="systolic_bp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.systolic_bp",
            unit="mmHg",
            physical_bounds=(40.0, 280.0),
        ),
        FeatureSpec(
            name="diastolic_bp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.diastolic_bp",
            unit="mmHg",
            physical_bounds=(20.0, 200.0),
        ),
        FeatureSpec(
            name="pain_score",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.pain_score",
            unit="0-10",
            physical_bounds=(0.0, 10.0),
        ),
        FeatureSpec(
            name="chief_complaint",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="canonical.triage.chief_complaint",
        ),
    ]
)


def fahrenheit_to_celsius(values: pd.Series) -> pd.Series:
    """Convert Fahrenheit temperature Series to Celsius, preserving NaNs."""
    numeric = pd.to_numeric(values, errors="coerce")
    return (numeric - 32.0) * (5.0 / 9.0)


def normalize_to_canonical_triage(
    df: pd.DataFrame,
    temperature_unit: Literal["F", "C"] = "C",
) -> pd.DataFrame:
    """Return a copy with canonical triage column names and Celsius temperatures."""
    out = df.copy()
    rename_map = {k: v for k, v in CANONICAL_TRIAGE_RENAMES.items() if k in out.columns}
    if rename_map:
        out = out.rename(columns=rename_map)

    if "temperature" in out.columns and "temperature_c" not in out.columns:
        if temperature_unit == "F":
            out["temperature_c"] = fahrenheit_to_celsius(out["temperature"])
        else:
            out["temperature_c"] = pd.to_numeric(out["temperature"], errors="coerce")
        out = out.drop(columns=["temperature"])
    elif "temperature_c" in out.columns and temperature_unit == "F":
        out["temperature_c"] = fahrenheit_to_celsius(out["temperature_c"])

    return out


def canonical_schema_for_columns(columns: set[str]) -> FeatureSchema:
    """Filter CANONICAL_TRIAGE_SCHEMA to features actually present in `columns`."""
    present = [spec for spec in CANONICAL_TRIAGE_SCHEMA.features if spec.name in columns]
    return FeatureSchema(features=present)
