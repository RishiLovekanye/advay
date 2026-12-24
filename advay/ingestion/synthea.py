"""Synthea CSV archive adapter for ADVAY DETERIORATION research experiments.

Extracts emergency-department encounters from Synthea CSV zip archives while:
- Stripping all synthetic PII/PHI columns at read time.
- Enforcing strict pre-index / initial-encounter feature boundaries.
- Computing a verified 24-hour experimental composite outcome (subsequent
  inpatient admission or recorded death in (index_timestamp, index_timestamp + 24h]).
- Refusing to fabricate 5-level ESI acuity labels (Synthea does not record ESI).
"""

import io
import zipfile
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
from advay.ingestion.baseline_history import extract_synthea_baseline_history

SYNTHEA_DETERIORATION_SCHEMA = FeatureSchema(
    features=[
        FeatureSpec(
            name="age_years",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.patients.BIRTHDATE_at_index",
            unit="years",
            physical_bounds=(0.0, 120.0),
        ),
        FeatureSpec(
            name="sex_at_birth",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.patients.GENDER",
        ),
        FeatureSpec(
            name="encounter_reason",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthea.encounters.REASONDESCRIPTION",
        ),
        FeatureSpec(
            name="prior_condition_count",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.conditions.count_prior_to_index",
            unit="count",
            physical_bounds=(0.0, 500.0),
        ),
        FeatureSpec(
            name="prior_active_medication_count",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.medications.active_prior_to_index",
            unit="count",
            physical_bounds=(0.0, 200.0),
        ),
        FeatureSpec(
            name="prior_ed_encounters_365d",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.encounters.emergency_prior_365d",
            unit="count",
            physical_bounds=(0.0, 100.0),
        ),
        FeatureSpec(
            name="prior_inpatient_encounters_365d",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthea.encounters.inpatient_prior_365d",
            unit="count",
            physical_bounds=(0.0, 100.0),
        ),
        FeatureSpec(
            name="heart_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthea.observations.Heart rate",
            unit="bpm",
            physical_bounds=(20.0, 260.0),
        ),
        FeatureSpec(
            name="systolic_bp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthea.observations.Systolic Blood Pressure",
            unit="mmHg",
            physical_bounds=(40.0, 280.0),
        ),
        FeatureSpec(
            name="respiratory_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthea.observations.Respiratory rate",
            unit="breaths/min",
            physical_bounds=(4.0, 60.0),
        ),
        FeatureSpec(
            name="pain_score",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthea.observations.Pain severity",
            unit="0-10",
            physical_bounds=(0.0, 10.0),
        ),
    ]
)


def _read_csv_from_zip(z: zipfile.ZipFile, suffix: str) -> pd.DataFrame:
    matches = [n for n in z.namelist() if n.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"Could not find '{suffix}' inside Synthea zip.")
    with z.open(matches[0]) as fh:
        return pd.read_csv(io.BytesIO(fh.read()))


def _read_csv_from_dir(csv_dir: Path, filename: str) -> pd.DataFrame:
    direct = csv_dir / filename
    if direct.is_file():
        return pd.read_csv(direct)
    nested = csv_dir / "csv" / filename
    if nested.is_file():
        return pd.read_csv(nested)
    raise FileNotFoundError(f"Could not find '{filename}' inside '{csv_dir}'.")


def load_synthea_deterioration_dataset(
    source_path: Path,
    dataset_id: str = "synthea_csv_nov2021",
    initial_window_hours: float = 1.0,
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Load emergency encounters from a Synthea CSV zip or extracted folder."""
    medications: pd.DataFrame | None = None
    if source_path.is_dir():
        patients = _read_csv_from_dir(source_path, "patients.csv")[
            ["Id", "BIRTHDATE", "DEATHDATE", "GENDER"]
        ].copy()
        encounters = _read_csv_from_dir(source_path, "encounters.csv")[
            ["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS", "REASONDESCRIPTION"]
        ].copy()
        observations = _read_csv_from_dir(source_path, "observations.csv")[
            ["DATE", "PATIENT", "ENCOUNTER", "DESCRIPTION", "VALUE"]
        ].copy()
        conditions = _read_csv_from_dir(source_path, "conditions.csv")[
            ["START", "PATIENT", "ENCOUNTER"]
        ].copy()
        if (source_path / "medications.csv").is_file():
            medications = _read_csv_from_dir(source_path, "medications.csv")[
                ["START", "STOP", "PATIENT"]
            ].copy()
    else:
        with zipfile.ZipFile(source_path) as z:
            patients = _read_csv_from_zip(z, "patients.csv")[
                ["Id", "BIRTHDATE", "DEATHDATE", "GENDER"]
            ].copy()
            encounters = _read_csv_from_zip(z, "encounters.csv")[
                ["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS", "REASONDESCRIPTION"]
            ].copy()
            observations = _read_csv_from_zip(z, "observations.csv")[
                ["DATE", "PATIENT", "ENCOUNTER", "DESCRIPTION", "VALUE"]
            ].copy()
            conditions = _read_csv_from_zip(z, "conditions.csv")[
                ["START", "PATIENT", "ENCOUNTER"]
            ].copy()
            if any(name.endswith("medications.csv") for name in z.namelist()):
                medications = _read_csv_from_zip(z, "medications.csv")[
                    ["START", "STOP", "PATIENT"]
                ].copy()

    encounters["START_TS"] = pd.to_datetime(encounters["START"], utc=True)
    encounters["STOP_TS"] = pd.to_datetime(encounters["STOP"], utc=True)
    ed = encounters[encounters["ENCOUNTERCLASS"] == "emergency"].copy()
    ed = ed.rename(
        columns={
            "Id": "encounter_id",
            "PATIENT": "patient_id",
            "START_TS": "index_timestamp",
            "REASONDESCRIPTION": "encounter_reason",
        }
    )

    # Demographics (PII already stripped)
    patients["BIRTH_TS"] = pd.to_datetime(patients["BIRTHDATE"], utc=True)
    patients["DEATH_TS"] = pd.to_datetime(patients["DEATHDATE"], utc=True, errors="coerce")
    pat_sub = patients[["Id", "BIRTH_TS", "DEATH_TS", "GENDER"]].rename(
        columns={"Id": "patient_id", "GENDER": "sex_at_birth"}
    )
    ed = ed.merge(pat_sub, on="patient_id", how="left")
    ed["age_years"] = (
        (ed["index_timestamp"] - ed["BIRTH_TS"]).dt.total_seconds() / (365.25 * 86400.0)
    ).round(1)

    # Strictly pre-index baseline history (START < index_timestamp)
    baseline = extract_synthea_baseline_history(
        ed, encounters, conditions=conditions, medications=medications
    )
    ed = ed.merge(baseline, on="encounter_id", how="left")
    for hist_col in (
        "prior_condition_count",
        "prior_active_medication_count",
        "prior_ed_encounters_365d",
        "prior_inpatient_encounters_365d",
    ):
        ed[hist_col] = ed[hist_col].fillna(0.0).astype(float)

    # Initial assessment observations strictly inside [index_timestamp, index_timestamp + window]
    obs_ed = observations[observations["ENCOUNTER"].isin(set(ed["encounter_id"]))].copy()
    obs_ed["OBS_TS"] = pd.to_datetime(obs_ed["DATE"], utc=True, errors="coerce")
    obs_ed = obs_ed.dropna(subset=["OBS_TS"])
    obs_ed = obs_ed.merge(
        ed[["encounter_id", "index_timestamp"]],
        left_on="ENCOUNTER",
        right_on="encounter_id",
        how="inner",
    )
    obs_ed = obs_ed[
        (obs_ed["OBS_TS"] >= obs_ed["index_timestamp"])
        & (obs_ed["OBS_TS"] <= obs_ed["index_timestamp"] + pd.Timedelta(hours=initial_window_hours))
    ]

    vital_map = {
        "Heart rate": "heart_rate",
        "Systolic Blood Pressure": "systolic_bp",
        "Respiratory rate": "respiratory_rate",
        "Pain severity - 0-10 verbal numeric rating [Score] - Reported": "pain_score",
    }
    for desc, col_name in vital_map.items():
        sub = obs_ed[obs_ed["DESCRIPTION"] == desc].copy()
        sub[col_name] = pd.to_numeric(sub["VALUE"], errors="coerce")
        first_vals = sub.groupby("encounter_id")[col_name].first()
        ed = ed.merge(first_vals, on="encounter_id", how="left")

    # Verified 24h experimental composite outcome: inpatient admission OR death in (0, 24h]
    window = pd.Timedelta(hours=24)
    inpatient = encounters[encounters["ENCOUNTERCLASS"] == "inpatient"][
        ["PATIENT", "START_TS"]
    ].rename(columns={"PATIENT": "patient_id", "START_TS": "INP_TS"})
    inp_merge = ed[["encounter_id", "patient_id", "index_timestamp"]].merge(
        inpatient, on="patient_id", how="left"
    )
    inp_valid = inp_merge[
        (inp_merge["INP_TS"] > inp_merge["index_timestamp"])
        & (inp_merge["INP_TS"] <= inp_merge["index_timestamp"] + window)
    ]
    earliest_inp = inp_valid.groupby("encounter_id")["INP_TS"].min().rename("EARLIEST_INP")
    ed = ed.merge(earliest_inp, on="encounter_id", how="left")

    death_valid = (ed["DEATH_TS"] > ed["index_timestamp"]) & (
        ed["DEATH_TS"] <= ed["index_timestamp"] + window
    )
    death_ts_valid = ed["DEATH_TS"].where(death_valid)

    outcome_ts = pd.concat([ed["EARLIEST_INP"], death_ts_valid], axis=1).min(axis=1)
    ed["deterioration_24h"] = outcome_ts.notna().astype(int)
    ed["outcome_timestamp"] = pd.to_datetime(outcome_ts, utc=True)

    inp_ts = pd.to_datetime(ed["EARLIEST_INP"], utc=True)
    dth_ts = pd.to_datetime(death_ts_valid, utc=True)
    sources = []
    for i_t, d_t in zip(inp_ts, dth_ts, strict=True):
        if pd.notna(i_t) and (pd.isna(d_t) or i_t <= d_t):
            sources.append("encounters.inpatient.START")
        elif pd.notna(d_t):
            sources.append("patients.DEATHDATE")
        else:
            sources.append("none")
    ed["outcome_event_source"] = sources
    ed["outcome_definition"] = "synthea_experimental_inpatient_or_death_24h_proxy"

    # Synthea patients remain under longitudinal observation until dataset end or death
    dataset_max_ts = encounters["STOP_TS"].max()
    ed["observation_end_timestamp"] = ed["DEATH_TS"].fillna(dataset_max_ts)
    # Exclude encounters within the final 24h of the dataset without confirmed outcome
    valid_obs_mask = (ed["deterioration_24h"] == 1) | (
        ed["observation_end_timestamp"] >= ed["index_timestamp"] + window
    )
    ed = ed[valid_obs_mask].reset_index(drop=True)

    keep_cols = [
        "encounter_id",
        "patient_id",
        "index_timestamp",
        "age_years",
        "sex_at_birth",
        "encounter_reason",
        "prior_condition_count",
        "prior_active_medication_count",
        "prior_ed_encounters_365d",
        "prior_inpatient_encounters_365d",
        "heart_rate",
        "systolic_bp",
        "respiratory_rate",
        "pain_score",
        "deterioration_24h",
        "outcome_timestamp",
        "observation_end_timestamp",
        "outcome_event_source",
        "outcome_definition",
    ]
    out_df = ed[keep_cols].copy()

    card = DatasetCard(
        dataset_id=dataset_id,
        dataset_version="nov2021-sample",
        is_synthetic=True,
        license_name="CC0-1.0-Synthea-Sample",
        documentation_uri="https://synthea.mitre.org/downloads",
        supports_five_level_esi=False,
        supports_24h_deterioration=True,
        outcome_validation_status=OutcomeValidationStatus.SYNTHETIC_PROXY,
        notes=(
            "Synthea synthetic EHR sample. No 5-level ESI acuity labels exist; "
            "deterioration_24h is an EXPERIMENTAL SYNTHETIC PROXY (inpatient admission "
            "or recorded death in (index_timestamp, index_timestamp + 24h]), NOT a "
            "clinically validated deterioration outcome."
        ),
    )
    return out_df, card, SYNTHEA_DETERIORATION_SCHEMA
