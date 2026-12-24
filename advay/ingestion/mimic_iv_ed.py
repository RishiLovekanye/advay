"""MIMIC-IV-ED v2.2 & MIMIC-IV adapter for ADVAY ACUITY and ADVAY DETERIORATION.

This module provides schema-validated ingestion for local MIMIC-IV-ED / MIMIC-IV
CSV (or .csv.gz) exports obtained through authorized PhysioNet access (or the
open MIMIC-IV-ED Demo). It does NOT download data or bypass access controls.

Important governance & auditability notes:
- Sets `is_synthetic=False` on the returned DatasetCard so `allow_real_patient_data=False`
  continues to block accidental non-synthetic runs unless explicitly enabled.
- For ADVAY DETERIORATION, `deterioration_24h` is an *engineered* composite outcome
  (never presented as a hospital-documented ground-truth label); `outcome_event_source`
  and `outcome_definition` are preserved on every row for auditing.
- Encounters lacking a documented 24-hour observation window without a qualifying
  event are excluded rather than labeled negative.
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

MIMIC_ED_FEATURE_SCHEMA = FeatureSchema(
    features=[
        FeatureSpec(
            name="gender",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="mimic_iv_ed.edstays.gender",
        ),
        FeatureSpec(
            name="temperature",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.temperature",
            unit="F",
            physical_bounds=(80.0, 112.0),
        ),
        FeatureSpec(
            name="heartrate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.heartrate",
            unit="bpm",
            physical_bounds=(20.0, 260.0),
        ),
        FeatureSpec(
            name="resprate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.resprate",
            unit="breaths/min",
            physical_bounds=(4.0, 60.0),
        ),
        FeatureSpec(
            name="o2sat",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.o2sat",
            unit="%",
            physical_bounds=(50.0, 100.0),
        ),
        FeatureSpec(
            name="sbp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.sbp",
            unit="mmHg",
            physical_bounds=(40.0, 280.0),
        ),
        FeatureSpec(
            name="dbp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.dbp",
            unit="mmHg",
            physical_bounds=(20.0, 200.0),
        ),
        FeatureSpec(
            name="pain",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.pain",
            unit="0-10",
            physical_bounds=(0.0, 10.0),
        ),
        FeatureSpec(
            name="chiefcomplaint",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="mimic_iv_ed.triage.chiefcomplaint",
        ),
    ]
)


def _read_mimic_table(directory: Path, table_name: str) -> pd.DataFrame:
    """Read `<table_name>.csv` or `<table_name>.csv.gz` from `directory`."""
    csv_path = directory / f"{table_name}.csv"
    gz_path = directory / f"{table_name}.csv.gz"
    if csv_path.is_file():
        return pd.read_csv(csv_path)
    if gz_path.is_file():
        return pd.read_csv(gz_path, compression="gzip")
    raise FileNotFoundError(
        f"Expected '{table_name}.csv' or '{table_name}.csv.gz' in '{directory}'."
    )


def _load_ed_triage_base(ed_dir: Path) -> pd.DataFrame:
    edstays = _read_mimic_table(ed_dir, "edstays")
    triage = _read_mimic_table(ed_dir, "triage")

    stay_cols = ["subject_id", "stay_id", "intime", "outtime"]
    if "hadm_id" in edstays.columns:
        stay_cols.append("hadm_id")
    if "gender" in edstays.columns:
        stay_cols.append("gender")

    triage_cols = [
        c
        for c in (
            "stay_id",
            "temperature",
            "heartrate",
            "resprate",
            "o2sat",
            "sbp",
            "dbp",
            "pain",
            "acuity",
            "chiefcomplaint",
        )
        if c in triage.columns
    ]

    merged = edstays[stay_cols].merge(triage[triage_cols], on="stay_id", how="inner")
    merged = merged.rename(
        columns={
            "stay_id": "encounter_id",
            "subject_id": "patient_id",
            "intime": "index_timestamp",
        }
    )
    merged["encounter_id"] = merged["encounter_id"].astype(str)
    merged["patient_id"] = merged["patient_id"].astype(str)
    merged["index_timestamp"] = pd.to_datetime(merged["index_timestamp"], utc=True)
    merged["outtime"] = pd.to_datetime(merged["outtime"], utc=True, errors="coerce")

    for num_col in ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"):
        if num_col in merged.columns:
            merged[num_col] = pd.to_numeric(merged[num_col], errors="coerce")

    return merged


def load_mimic_ed_acuity(
    ed_dir: Path,
    is_demo: bool = False,
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Load MIMIC-IV-ED v2.2 encounters with documented 5-level ESI acuity labels."""
    df = _load_ed_triage_base(ed_dir)
    if "acuity" not in df.columns:
        raise ValueError("MIMIC-IV-ED triage table must contain 'acuity' column.")

    df["acuity_level"] = pd.to_numeric(df["acuity"], errors="coerce")
    df = df[df["acuity_level"].isin([1, 2, 3, 4, 5])].copy()
    df["acuity_level"] = df["acuity_level"].astype(int)

    card = DatasetCard(
        dataset_id="mimic_iv_ed_demo_v2_2" if is_demo else "mimic_iv_ed_v2_2",
        dataset_version="2.2",
        is_synthetic=False,
        license_name=(
            "PhysioNet-Open-Demo-2.2" if is_demo else "PhysioNet-Credentialed-DUA-1.5.0"
        ),
        documentation_uri="https://physionet.org/content/mimic-iv-ed/2.2/",
        supports_five_level_esi=True,
        supports_24h_deterioration=False,
        outcome_validation_status=OutcomeValidationStatus.CLINICALLY_VALIDATED,
        notes="MIMIC-IV-ED v2.2 initial triage records with documented 5-level ESI acuity.",
    )
    return df.reset_index(drop=True), card, MIMIC_ED_FEATURE_SCHEMA


def load_mimic_ed_deterioration(
    ed_dir: Path,
    hosp_dir: Path | None = None,
    icu_dir: Path | None = None,
    outcome_definition: str = "icu_admission_or_in_hospital_death_within_24h",
    is_demo: bool = False,
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Load MIMIC-IV-ED + MIMIC-IV encounters with engineered, audited 24h deterioration."""
    df = _load_ed_triage_base(ed_dir)
    window = pd.Timedelta(hours=24)

    df["icu_event_ts"] = pd.NaT
    df["death_event_ts"] = pd.NaT
    df["hosp_disch_ts"] = pd.NaT

    if icu_dir is not None:
        icustays = _read_mimic_table(icu_dir, "icustays")[["hadm_id", "intime"]].copy()
        icustays["icu_intime"] = pd.to_datetime(icustays["intime"], utc=True, errors="coerce")
        if "hadm_id" in df.columns:
            icu_m = df[["encounter_id", "hadm_id", "index_timestamp"]].merge(
                icustays[["hadm_id", "icu_intime"]], on="hadm_id", how="left"
            )
            valid_icu = icu_m[
                (icu_m["icu_intime"] > icu_m["index_timestamp"])
                & (icu_m["icu_intime"] <= icu_m["index_timestamp"] + window)
            ]
            earliest_icu = valid_icu.groupby("encounter_id")["icu_intime"].min()
            df["icu_event_ts"] = df["encounter_id"].map(earliest_icu)

    if hosp_dir is not None:
        admissions = _read_mimic_table(hosp_dir, "admissions")[
            ["hadm_id", "dischtime", "deathtime"]
        ].copy()
        admissions["disch_ts"] = pd.to_datetime(
            admissions["dischtime"], utc=True, errors="coerce"
        )
        admissions["death_ts"] = pd.to_datetime(
            admissions["deathtime"], utc=True, errors="coerce"
        )
        if "hadm_id" in df.columns:
            adm_m = df[["encounter_id", "hadm_id", "index_timestamp"]].merge(
                admissions[["hadm_id", "disch_ts", "death_ts"]], on="hadm_id", how="left"
            )
            valid_death = adm_m[
                (adm_m["death_ts"] > adm_m["index_timestamp"])
                & (adm_m["death_ts"] <= adm_m["index_timestamp"] + window)
            ]
            earliest_death = valid_death.groupby("encounter_id")["death_ts"].min()
            df["death_event_ts"] = df["encounter_id"].map(earliest_death)
            df["hosp_disch_ts"] = df["encounter_id"].map(
                adm_m.groupby("encounter_id")["disch_ts"].max()
            )

    icu_ts = pd.to_datetime(df["icu_event_ts"], utc=True)
    death_ts = pd.to_datetime(df["death_event_ts"], utc=True)
    outcome_ts = pd.concat([icu_ts, death_ts], axis=1).min(axis=1)

    sources = []
    for i_ts, d_ts in zip(icu_ts, death_ts, strict=True):
        if pd.notna(i_ts) and (pd.isna(d_ts) or i_ts <= d_ts):
            sources.append("icustays.intime")
        elif pd.notna(d_ts):
            sources.append("admissions.deathtime")
        else:
            sources.append("none")

    df["deterioration_24h"] = outcome_ts.notna().astype(int)
    df["outcome_timestamp"] = pd.to_datetime(outcome_ts, utc=True)
    df["outcome_event_source"] = sources
    df["outcome_definition"] = outcome_definition

    obs_end = pd.concat(
        [pd.to_datetime(df["outtime"], utc=True), pd.to_datetime(df["hosp_disch_ts"], utc=True)],
        axis=1,
    ).max(axis=1)
    df["observation_end_timestamp"] = obs_end

    # Exclude encounters lacking a full 24h observation window when negative
    sufficient_mask = (df["deterioration_24h"] == 1) | (
        df["observation_end_timestamp"] >= df["index_timestamp"] + window
    )
    df = df[sufficient_mask].drop(
        columns=["icu_event_ts", "death_event_ts", "hosp_disch_ts"]
    )

    card = DatasetCard(
        dataset_id=(
            "mimic_iv_ed_deterioration_demo_v2_2" if is_demo else "mimic_iv_ed_deterioration_v2_2"
        ),
        dataset_version="2.2",
        is_synthetic=False,
        license_name=(
            "PhysioNet-Open-Demo-2.2" if is_demo else "PhysioNet-Credentialed-DUA-1.5.0"
        ),
        documentation_uri="https://physionet.org/content/mimic-iv-ed/2.2/",
        supports_five_level_esi=False,
        supports_24h_deterioration=True,
        outcome_validation_status=OutcomeValidationStatus.ENGINEERED_UNVALIDATED,
        notes=(
            f"Engineered 24h composite outcome ({outcome_definition}); "
            "NOT a hospital-documented ground-truth label. Event source and "
            "timestamp are preserved in outcome_event_source / outcome_timestamp."
        ),
    )
    return df.reset_index(drop=True), card, MIMIC_ED_FEATURE_SCHEMA
