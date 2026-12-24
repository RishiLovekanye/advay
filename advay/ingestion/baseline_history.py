"""Strict pre-index longitudinal baseline history extraction (P1).

Only records strictly preceding `index_timestamp` (`START < index_timestamp`)
are eligible, preventing future information and target leakage.
"""

import pandas as pd


def extract_synthea_baseline_history(
    target_encounters: pd.DataFrame,
    all_encounters: pd.DataFrame,
    conditions: pd.DataFrame | None = None,
    medications: pd.DataFrame | None = None,
    lookback_days: int = 365,
) -> pd.DataFrame:
    """Compute strictly pre-index baseline history features per target encounter."""
    if target_encounters.empty:
        return pd.DataFrame(
            columns=[
                "encounter_id",
                "prior_condition_count",
                "prior_active_medication_count",
                "prior_ed_encounters_365d",
                "prior_inpatient_encounters_365d",
            ]
        )

    targets = target_encounters[["encounter_id", "patient_id", "index_timestamp"]].copy()
    targets["_idx_ts"] = pd.to_datetime(targets["index_timestamp"], utc=True)
    lookback_delta = pd.Timedelta(days=lookback_days)

    # 1. Prior encounters (strictly START < index_timestamp and different encounter_id)
    enc = all_encounters[["Id", "PATIENT", "START", "ENCOUNTERCLASS"]].copy()
    enc["_enc_start"] = pd.to_datetime(enc["START"], utc=True, errors="coerce")
    enc = enc.dropna(subset=["_enc_start"])

    enc_joined = targets.merge(
        enc, left_on="patient_id", right_on="PATIENT", how="left"
    )
    prior_enc = enc_joined[
        (enc_joined["Id"] != enc_joined["encounter_id"])
        & (enc_joined["_enc_start"] < enc_joined["_idx_ts"])
        & (enc_joined["_enc_start"] >= enc_joined["_idx_ts"] - lookback_delta)
    ]

    ed_counts = (
        prior_enc[prior_enc["ENCOUNTERCLASS"] == "emergency"]
        .groupby("encounter_id")
        .size()
        .rename("prior_ed_encounters_365d")
    )
    inp_counts = (
        prior_enc[prior_enc["ENCOUNTERCLASS"] == "inpatient"]
        .groupby("encounter_id")
        .size()
        .rename("prior_inpatient_encounters_365d")
    )

    # 2. Prior conditions (strictly START < index_timestamp)
    if conditions is not None and not conditions.empty:
        cond = conditions[["PATIENT", "START"]].copy()
        cond["_cond_start"] = pd.to_datetime(cond["START"], utc=True, errors="coerce")
        cond = cond.dropna(subset=["_cond_start"])
        cond_joined = targets.merge(
            cond, left_on="patient_id", right_on="PATIENT", how="left"
        )
        prior_cond = cond_joined[cond_joined["_cond_start"] < cond_joined["_idx_ts"]]
        cond_counts = prior_cond.groupby("encounter_id").size().rename("prior_condition_count")
    else:
        cond_counts = pd.Series(dtype="int64", name="prior_condition_count")

    # 3. Prior medications (strictly START < index_timestamp, and active or unstopped)
    if medications is not None and not medications.empty:
        med = medications[["PATIENT", "START", "STOP"]].copy()
        med["_med_start"] = pd.to_datetime(med["START"], utc=True, errors="coerce")
        med["_med_stop"] = pd.to_datetime(med["STOP"], utc=True, errors="coerce")
        med = med.dropna(subset=["_med_start"])
        med_joined = targets.merge(
            med, left_on="patient_id", right_on="PATIENT", how="left"
        )
        prior_med = med_joined[
            (med_joined["_med_start"] < med_joined["_idx_ts"])
            & (med_joined["_med_stop"].isna() | (med_joined["_med_stop"] >= med_joined["_idx_ts"]))
        ]
        med_counts = (
            prior_med.groupby("encounter_id").size().rename("prior_active_medication_count")
        )
    else:
        med_counts = pd.Series(dtype="int64", name="prior_active_medication_count")

    result = targets[["encounter_id"]].copy()
    for series, col_name in (
        (cond_counts, "prior_condition_count"),
        (med_counts, "prior_active_medication_count"),
        (ed_counts, "prior_ed_encounters_365d"),
        (inp_counts, "prior_inpatient_encounters_365d"),
    ):
        result[col_name] = result["encounter_id"].map(series).fillna(0).astype(int)

    return result
