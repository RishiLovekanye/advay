"""Reproducible 6-layer ADVAY_DATA builder from raw datasets and trained artifacts."""

import json
import shutil
from pathlib import Path

import pandas as pd

from advay.core import AdvayConfig, SplitStrategy, TaskType
from advay.ingestion import (
    MIMIC_ED_FEATURE_SCHEMA,
    SYNTHEA_DETERIORATION_SCHEMA,
    generate_synthetic_acuity_dataset,
    load_synthea_deterioration_dataset,
    split_dataset,
)


def build_advay_data_layers(
    synthea_source_dir: Path = Path("data/synthea_nov2021/csv"),
    advay_data_root: Path = Path("ADVAY_DATA"),
    artifacts_root: Path = Path("artifacts_store"),
) -> dict[str, int]:
    """Populate the 6-layer ADVAY_DATA directory structure reproducibly."""
    raw_synthea = advay_data_root / "01_RAW_DATA" / "SYNTHEA"
    for sub in (
        raw_synthea,
        advay_data_root / "01_RAW_DATA" / "MIMIC_IV",
        advay_data_root / "01_RAW_DATA" / "MIMIC_IV_ED",
        advay_data_root / "01_RAW_DATA" / "EICU",
        advay_data_root / "02_PROCESSED_DATA",
        advay_data_root / "03_LABELS",
        advay_data_root / "04_DATA_DICTIONARY",
        advay_data_root / "05_TRAINING",
        advay_data_root / "06_EVALUATION",
    ):
        sub.mkdir(parents=True, exist_ok=True)

    # 01_RAW_DATA/SYNTHEA: copy untouched original 18 CSVs if not already present
    for src_csv in sorted(synthea_source_dir.glob("*.csv")):
        dst_csv = raw_synthea / src_csv.name
        if not dst_csv.exists():
            shutil.copy2(src_csv, dst_csv)

    # 02_PROCESSED_DATA: build from 01_RAW_DATA/SYNTHEA
    det_df, det_card, det_schema = load_synthea_deterioration_dataset(
        raw_synthea, dataset_id="synthea_csv_nov2021"
    )
    encounters_raw = pd.read_csv(
        raw_synthea / "encounters.csv", usecols=["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS"]
    )
    meds_raw = pd.read_csv(raw_synthea / "medications.csv", usecols=["PATIENT", "START"])
    allergies_raw = pd.read_csv(raw_synthea / "allergies.csv", usecols=["PATIENT", "START"])
    obs_raw = pd.read_csv(
        raw_synthea / "observations.csv",
        usecols=[
            "DATE",
            "PATIENT",
            "ENCOUNTER",
            "CATEGORY",
            "CODE",
            "DESCRIPTION",
            "VALUE",
            "UNITS",
        ],
    )

    meds_raw["START_TS"] = pd.to_datetime(meds_raw["START"], utc=True, errors="coerce")
    allergies_raw["START_TS"] = pd.to_datetime(allergies_raw["START"], utc=True, errors="coerce")
    encounters_raw["START_TS"] = pd.to_datetime(encounters_raw["START"], utc=True, errors="coerce")

    ed_keys = det_df[["encounter_id", "patient_id", "index_timestamp"]].copy()
    prior_meds = (
        ed_keys.merge(meds_raw, left_on="patient_id", right_on="PATIENT", how="left")
        .query("START_TS < index_timestamp")
        .groupby("encounter_id")
        .size()
        .rename("prior_medication_count")
    )
    prior_allergies = (
        ed_keys.merge(allergies_raw, left_on="patient_id", right_on="PATIENT", how="left")
        .query("START_TS < index_timestamp")
        .groupby("encounter_id")
        .size()
        .rename("prior_allergy_count")
    )
    prior_enc = (
        ed_keys.merge(encounters_raw, left_on="patient_id", right_on="PATIENT", how="left")
        .query("START_TS < index_timestamp")
        .groupby("encounter_id")
        .size()
        .rename("prior_encounter_count")
    )

    patient_history = det_df[
        ["encounter_id", "patient_id", "index_timestamp", "prior_condition_count"]
    ].copy()
    patient_history["prior_medication_count"] = (
        patient_history["encounter_id"].map(prior_meds).fillna(0).astype(int)
    )
    patient_history["prior_allergy_count"] = (
        patient_history["encounter_id"].map(prior_allergies).fillna(0).astype(int)
    )
    patient_history["prior_encounter_count"] = (
        patient_history["encounter_id"].map(prior_enc).fillna(0).astype(int)
    )
    patient_history.to_csv(
        advay_data_root / "02_PROCESSED_DATA" / "patient_history.csv", index=False
    )

    feature_cols = [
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
    ]
    encounter_features = det_df[feature_cols].copy()
    encounter_features.to_csv(
        advay_data_root / "02_PROCESSED_DATA" / "encounter_features.csv", index=False
    )

    obs_raw[obs_raw["CATEGORY"] == "vital-signs"].to_csv(
        advay_data_root / "02_PROCESSED_DATA" / "vital_signs.csv", index=False
    )
    obs_raw[obs_raw["CATEGORY"] == "laboratory"].to_csv(
        advay_data_root / "02_PROCESSED_DATA" / "lab_results.csv", index=False
    )

    clinical_events = encounters_raw[
        encounters_raw["ENCOUNTERCLASS"].isin(["emergency", "inpatient", "urgentcare"])
    ].rename(
        columns={
            "Id": "encounter_id",
            "PATIENT": "patient_id",
            "ENCOUNTERCLASS": "event_type",
            "START": "event_timestamp",
            "STOP": "event_end_timestamp",
        }
    )[["encounter_id", "patient_id", "event_type", "event_timestamp", "event_end_timestamp"]]
    clinical_events.to_csv(
        advay_data_root / "02_PROCESSED_DATA" / "clinical_events.csv", index=False
    )

    # 03_LABELS: Synthea has NO 5-level ESI labels -> header-only esi_labels.csv
    pd.DataFrame(
        columns=[
            "encounter_id",
            "patient_id",
            "index_timestamp",
            "acuity_level",
            "label_source",
            "is_verified",
        ]
    ).to_csv(advay_data_root / "03_LABELS" / "esi_labels.csv", index=False)

    det_df[
        [
            "encounter_id",
            "patient_id",
            "index_timestamp",
            "deterioration_24h",
            "outcome_timestamp",
            "observation_end_timestamp",
        ]
    ].to_csv(advay_data_root / "03_LABELS" / "deterioration_labels.csv", index=False)

    evidence = det_df[
        [
            "encounter_id",
            "deterioration_24h",
            "outcome_timestamp",
            "observation_end_timestamp",
            "outcome_event_source",
            "outcome_definition",
        ]
    ].copy()
    evidence.to_csv(advay_data_root / "03_LABELS" / "outcome_evidence.csv", index=False)

    # 04_DATA_DICTIONARY
    dict_rows = []
    for schema_name, schema in (
        ("synthea_deterioration", det_schema),
        ("mimic_iv_ed_acuity", MIMIC_ED_FEATURE_SCHEMA),
    ):
        for f in schema.features:
            low, high = f.physical_bounds if f.physical_bounds is not None else (None, None)
            dict_rows.append(
                {
                    "schema": schema_name,
                    "feature_name": f.name,
                    "dtype": f.dtype.value,
                    "collection_phase": f.collection_phase.value,
                    "provenance": f.provenance,
                    "unit": f.unit or "",
                    "physical_bounds_low": low,
                    "physical_bounds_high": high,
                }
            )
    pd.DataFrame(dict_rows).to_csv(
        advay_data_root / "04_DATA_DICTIONARY" / "feature_dictionary.csv", index=False
    )

    thresh_rows = [
        {
            "feature_name": r["feature_name"],
            "unit": r["unit"],
            "physical_bounds_low": r["physical_bounds_low"],
            "physical_bounds_high": r["physical_bounds_high"],
            "threshold_purpose": "software_data_quality_bounds_only_not_clinical",
        }
        for r in dict_rows
        if r["physical_bounds_low"] is not None
    ]
    pd.DataFrame(thresh_rows).to_csv(
        advay_data_root / "04_DATA_DICTIONARY" / "clinical_thresholds.csv", index=False
    )

    ac_df, ac_card, _ = generate_synthetic_acuity_dataset(n_encounters=600, seed=42)
    pd.DataFrame([det_card.model_dump(), ac_card.model_dump()]).to_csv(
        advay_data_root / "04_DATA_DICTIONARY" / "dataset_provenance.csv", index=False
    )

    # 05_TRAINING: patient-level splits
    cfg = AdvayConfig(seed=42)
    det_splits = split_dataset(
        det_df,
        strategy=SplitStrategy.PATIENT_GROUP,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        seed=cfg.seed,
    )
    det_splits.train.to_csv(
        advay_data_root / "05_TRAINING" / "deterioration_train.csv", index=False
    )
    det_splits.val.to_csv(
        advay_data_root / "05_TRAINING" / "deterioration_validation.csv", index=False
    )
    det_splits.test.to_csv(advay_data_root / "05_TRAINING" / "deterioration_test.csv", index=False)

    ac_splits = split_dataset(
        ac_df,
        strategy=SplitStrategy.PATIENT_GROUP,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        seed=cfg.seed,
    )
    ac_splits.train.to_csv(advay_data_root / "05_TRAINING" / "acuity_train.csv", index=False)
    ac_splits.val.to_csv(advay_data_root / "05_TRAINING" / "acuity_validation.csv", index=False)
    ac_splits.test.to_csv(advay_data_root / "05_TRAINING" / "acuity_test.csv", index=False)

    # 06_EVALUATION: aggregate real metrics from artifacts_store
    metric_rows = []
    for rep_path in sorted(artifacts_root.glob("*/*/evaluation_report.json")):
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        metric_rows.append(
            {
                "task": rep["task"],
                "run_id": rep["run_id"],
                "split_name": rep["split_name"],
                "n_samples": rep["n_samples"],
                "accuracy": rep.get("accuracy"),
                "macro_f1": rep.get("macro_f1"),
                "auroc": rep.get("auroc"),
                "auprc": rep.get("auprc"),
                "brier_score": rep.get("brier_score"),
                "ece": rep.get("expected_calibration_error"),
            }
        )
    pd.DataFrame(metric_rows).to_csv(
        advay_data_root / "06_EVALUATION" / "model_metrics.csv", index=False
    )

    # Bias / subgroup missingness & base-rate summary by sex_at_birth on test splits
    bias_rows = []
    for task_label, split_df, target_col in (
        (TaskType.DETERIORATION.value, det_splits.test, "deterioration_24h"),
        (TaskType.ACUITY.value, ac_splits.test, "acuity_level"),
    ):
        for sex_val, grp in split_df.groupby("sex_at_birth", dropna=False):
            bias_rows.append(
                {
                    "task": task_label,
                    "subgroup_feature": "sex_at_birth",
                    "subgroup_value": str(sex_val),
                    "n_samples": len(grp),
                    "target_mean": round(float(grp[target_col].mean()), 6),
                }
            )
    pd.DataFrame(bias_rows).to_csv(
        advay_data_root / "06_EVALUATION" / "bias_analysis.csv", index=False
    )

    # Data quality report on encounter_features.csv
    dq_rows = []
    for spec in SYNTHEA_DETERIORATION_SCHEMA.features:
        col = encounter_features[spec.name]
        missing_cnt = int(col.isna().sum())
        oob_cnt = 0
        if spec.physical_bounds is not None:
            low, high = spec.physical_bounds
            num = pd.to_numeric(col, errors="coerce")
            oob_cnt = int(((num < low) | (num > high)).sum())
        dq_rows.append(
            {
                "feature_name": spec.name,
                "total_rows": len(encounter_features),
                "missing_count": missing_cnt,
                "missing_fraction": round(missing_cnt / max(1, len(encounter_features)), 6),
                "out_of_physical_bounds_count": oob_cnt,
            }
        )
    pd.DataFrame(dq_rows).to_csv(
        advay_data_root / "06_EVALUATION" / "data_quality_report.csv", index=False
    )

    return {
        "raw_synthea_files": len(list(raw_synthea.glob("*.csv"))),
        "processed_encounters": len(encounter_features),
        "evaluation_runs": len(metric_rows),
    }


if __name__ == "__main__":
    summary = build_advay_data_layers()
    print("ADVAY_DATA build summary:", summary)
