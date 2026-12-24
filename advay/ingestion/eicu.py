"""eICU Collaborative Research Database adapter for external validation.

Reads standard eICU `patient.csv` (or `.csv.gz`) and optional `apachePatientResult.csv`
for external validation of ADVAY DETERIORATION. Because eICU uses unit-relative
minute offsets (`unitdischargeoffset`), a fixed UTC reference anchor is used when
calendar dates are absent and explicitly documented in DatasetCard.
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

EICU_FEATURE_SCHEMA = FeatureSchema(
    features=[
        FeatureSpec(
            name="age_years",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="eicu.patient.age",
            unit="years",
            physical_bounds=(0.0, 120.0),
        ),
        FeatureSpec(
            name="gender",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="eicu.patient.gender",
        ),
        FeatureSpec(
            name="apacheadmissiondx",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.ASSESSMENT_INITIAL,
            provenance="eicu.patient.apacheadmissiondx",
        ),
        FeatureSpec(
            name="admissionheight",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.ASSESSMENT_INITIAL,
            provenance="eicu.patient.admissionheight",
            unit="cm",
            physical_bounds=(30.0, 250.0),
        ),
        FeatureSpec(
            name="admissionweight",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.ASSESSMENT_INITIAL,
            provenance="eicu.patient.admissionweight",
            unit="kg",
            physical_bounds=(1.0, 350.0),
        ),
    ]
)


def _read_eicu_table(directory: Path, table_name: str) -> pd.DataFrame:
    csv_path = directory / f"{table_name}.csv"
    gz_path = directory / f"{table_name}.csv.gz"
    if csv_path.is_file():
        return pd.read_csv(csv_path)
    if gz_path.is_file():
        return pd.read_csv(gz_path, compression="gzip")
    raise FileNotFoundError(
        f"Expected '{table_name}.csv' or '{table_name}.csv.gz' in '{directory}'."
    )


def load_eicu_deterioration(
    eicu_dir: Path,
    outcome_definition: str = "icu_mortality_within_24h_of_unit_admit",
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Load eICU `patient.csv` for external 24h ICU mortality validation."""
    pat = _read_eicu_table(eicu_dir, "patient")
    required = {"patientunitstayid", "uniquepid", "unitdischargeoffset", "unitdischargestatus"}
    missing = sorted(required - set(pat.columns))
    if missing:
        raise ValueError(f"eICU patient table missing required columns: {missing}")

    df = pat.copy()
    df["encounter_id"] = df["patientunitstayid"].astype(str)
    df["patient_id"] = df["uniquepid"].astype(str)

    # eICU de-identifies calendar dates; use deterministic UTC anchor + unitdischargeoffset
    anchor = pd.Timestamp("2020-01-01T00:00:00Z")
    df["index_timestamp"] = anchor
    df["age_years"] = pd.to_numeric(
        df["age"].replace({"> 89": "90"}) if "age" in df.columns else pd.Series(dtype=float),
        errors="coerce",
    )
    for col in ("admissionheight", "admissionweight"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    unit_mins = pd.to_numeric(df["unitdischargeoffset"], errors="coerce")
    status = df["unitdischargestatus"].fillna("").astype(str).str.strip()

    is_expired_24h = (status == "Expired") & (unit_mins > 0) & (unit_mins <= 1440.0)
    df["deterioration_24h"] = is_expired_24h.astype(int)
    df["outcome_timestamp"] = pd.to_datetime(
        anchor + pd.to_timedelta(unit_mins.where(is_expired_24h), unit="m"), utc=True
    )
    df["observation_end_timestamp"] = pd.to_datetime(
        anchor + pd.to_timedelta(unit_mins, unit="m"), utc=True
    )
    df["outcome_event_source"] = [
        "eicu.patient.unitdischargestatus" if flag else "none" for flag in is_expired_24h
    ]
    df["outcome_definition"] = outcome_definition

    # Exclude negative stays with < 24h ICU observation
    sufficient = (df["deterioration_24h"] == 1) | (unit_mins >= 1440.0)
    df = df[sufficient].reset_index(drop=True)

    card = DatasetCard(
        dataset_id="eicu_crd_v2_0",
        dataset_version="2.0",
        is_synthetic=False,
        license_name="PhysioNet-Credentialed-DUA-1.5.0",
        documentation_uri="https://physionet.org/content/eicu-crd/",
        supports_five_level_esi=False,
        supports_24h_deterioration=True,
        outcome_validation_status=OutcomeValidationStatus.ENGINEERED_UNVALIDATED,
        notes=(
            f"eICU external validation dataset ({outcome_definition}); "
            "calendar timestamps are relative to a de-identified unit-admit anchor."
        ),
    )
    return df, card, EICU_FEATURE_SCHEMA
