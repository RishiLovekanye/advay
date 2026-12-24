"""MIETIC v1.0.0 ingestion adapter for ADVAY ACUITY.

MIETIC (physionet.org/content/mietic/1.0.0/) provides 9,629 curated emergency
triage cases derived from MIMIC-IV-ED with documented 5-level ESI acuity.
"""

from pathlib import Path

import pandas as pd

from advay.core import (
    CollectionPhase,
    DatasetCard,
    FeatureDtype,
    FeatureSchema,
    FeatureSpec,
    OutcomeValidationStatus,
)

MIETIC_FEATURE_SCHEMA = FeatureSchema(
    features=[
        FeatureSpec(
            name="gender",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="mietic.gender",
        ),
        FeatureSpec(
            name="temperature",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.temperature",
            unit="F",
            physical_bounds=(80.0, 112.0),
        ),
        FeatureSpec(
            name="heartrate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.heartrate",
            unit="bpm",
            physical_bounds=(20.0, 260.0),
        ),
        FeatureSpec(
            name="resprate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.resprate",
            unit="breaths/min",
            physical_bounds=(4.0, 60.0),
        ),
        FeatureSpec(
            name="o2sat",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.o2sat",
            unit="%",
            physical_bounds=(50.0, 100.0),
        ),
        FeatureSpec(
            name="sbp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.sbp",
            unit="mmHg",
            physical_bounds=(40.0, 280.0),
        ),
        FeatureSpec(
            name="dbp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.dbp",
            unit="mmHg",
            physical_bounds=(20.0, 200.0),
        ),
        FeatureSpec(
            name="pain",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.pain",
            unit="0-10",
            physical_bounds=(0.0, 10.0),
        ),
        FeatureSpec(
            name="chiefcomplaint",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mietic.chiefcomplaint",
        ),
    ]
)


def load_mietic_acuity(csv_path: Path) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Load a local MIETIC CSV (or .csv.gz) export for ADVAY ACUITY."""
    df = pd.read_csv(csv_path)
    required = {"stay_id", "subject_id", "intime", "acuity"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"MIETIC CSV missing required columns: {missing}")

    out = df.rename(
        columns={
            "stay_id": "encounter_id",
            "subject_id": "patient_id",
            "intime": "index_timestamp",
        }
    ).copy()
    out["encounter_id"] = out["encounter_id"].astype(str)
    out["patient_id"] = out["patient_id"].astype(str)
    out["index_timestamp"] = pd.to_datetime(out["index_timestamp"], utc=True)

    label_col = "acuity_corrected" if "acuity_corrected" in out.columns else "acuity"
    out["acuity_level"] = pd.to_numeric(out[label_col], errors="coerce")
    out = out[out["acuity_level"].isin([1, 2, 3, 4, 5])].copy()
    out["acuity_level"] = out["acuity_level"].astype(int)

    for num_col in ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    card = DatasetCard(
        dataset_id="mietic_v1_0_0",
        dataset_version="1.0.0",
        is_synthetic=False,
        license_name="PhysioNet-Credentialed-DUA-1.5.0",
        documentation_uri="https://physionet.org/content/mietic/1.0.0/",
        supports_five_level_esi=True,
        supports_24h_deterioration=False,
        outcome_validation_status=OutcomeValidationStatus.CLINICALLY_VALIDATED,
        notes="MIETIC v1.0.0 curated ED triage dataset with 5-level ESI acuity.",
    )
    return out.reset_index(drop=True), card, MIETIC_FEATURE_SCHEMA
