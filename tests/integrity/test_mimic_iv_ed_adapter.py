"""Integrity and governance tests for the MIMIC-IV-ED v2.2 adapter."""

from pathlib import Path

import pandas as pd
import pytest

from advay.core import DataGovernanceError
from advay.ingestion import (
    load_mimic_ed_acuity,
    load_mimic_ed_deterioration,
    validate_acuity_dataset,
    validate_deterioration_dataset,
)


def _write_synthetic_mimic_tables(root: Path) -> tuple[Path, Path, Path]:
    ed_dir = root / "ed"
    hosp_dir = root / "hosp"
    icu_dir = root / "icu"
    for d in (ed_dir, hosp_dir, icu_dir):
        d.mkdir(parents=True, exist_ok=True)

    edstays = pd.DataFrame(
        {
            "subject_id": [101, 102, 103],
            "hadm_id": [1001, 1002, None],
            "stay_id": [5001, 5002, 5003],
            "intime": [
                "2026-01-01T08:00:00Z",
                "2026-01-02T09:00:00Z",
                "2026-01-03T10:00:00Z",
            ],
            "outtime": [
                "2026-01-01T12:00:00Z",
                "2026-01-02T14:00:00Z",
                "2026-01-03T13:00:00Z",  # 3h stay without hosp admission -> insufficient 24h obs
            ],
            "gender": ["F", "M", "F"],
        }
    )
    triage = pd.DataFrame(
        {
            "stay_id": [5001, 5002, 5003],
            "temperature": [98.6, None, 99.1],
            "heartrate": [118.0, 74.0, 82.0],
            "resprate": [24.0, 16.0, 18.0],
            "o2sat": [91.0, 99.0, 98.0],
            "sbp": [94.0, 122.0, 118.0],
            "dbp": [60.0, 78.0, 74.0],
            "pain": [8.0, 2.0, None],
            "acuity": [1, 3, 4],
            "chiefcomplaint": ["Dyspnea", "Knee pain", "Rash"],
        }
    )
    icustays = pd.DataFrame(
        {
            "hadm_id": [1001],
            "intime": ["2026-01-01T14:00:00Z"],  # 6h after ED arrival -> positive 24h event
        }
    )
    admissions = pd.DataFrame(
        {
            "hadm_id": [1001, 1002],
            "dischtime": ["2026-01-05T12:00:00Z", "2026-01-04T15:00:00Z"],
            "deathtime": [None, None],
        }
    )

    edstays.to_csv(ed_dir / "edstays.csv", index=False)
    triage.to_csv(ed_dir / "triage.csv", index=False)
    icustays.to_csv(icu_dir / "icustays.csv", index=False)
    admissions.to_csv(hosp_dir / "admissions.csv", index=False)
    return ed_dir, hosp_dir, icu_dir


def test_mimic_acuity_adapter_governance_and_validation(tmp_path: Path) -> None:
    ed_dir, _, _ = _write_synthetic_mimic_tables(tmp_path)
    df, card, schema = load_mimic_ed_acuity(ed_dir, is_demo=True)

    # Default governance blocks non-synthetic datasets
    with pytest.raises(DataGovernanceError, match="non-synthetic"):
        validate_acuity_dataset(df, card, schema, allow_real_patient_data=False)

    validate_acuity_dataset(df, card, schema, allow_real_patient_data=True)
    assert list(df["acuity_level"]) == [1, 3, 4]
    assert pd.isna(df.loc[df["encounter_id"] == "5002", "temperature"].iloc[0])


def test_mimic_deterioration_adapter_audits_events_and_excludes_short_followup(
    tmp_path: Path,
) -> None:
    ed_dir, hosp_dir, icu_dir = _write_synthetic_mimic_tables(tmp_path)
    df, card, schema = load_mimic_ed_deterioration(
        ed_dir, hosp_dir=hosp_dir, icu_dir=icu_dir, is_demo=True
    )

    validate_deterioration_dataset(df, card, schema, allow_real_patient_data=True)
    # 5003 had only 3h observation and no event -> excluded, not labeled negative
    assert set(df["encounter_id"]) == {"5001", "5002"}
    assert df.loc[df["encounter_id"] == "5001", "deterioration_24h"].iloc[0] == 1
    assert (
        df.loc[df["encounter_id"] == "5001", "outcome_event_source"].iloc[0]
        == "icustays.intime"
    )
    assert df.loc[df["encounter_id"] == "5002", "deterioration_24h"].iloc[0] == 0
    assert df.loc[df["encounter_id"] == "5002", "outcome_event_source"].iloc[0] == "none"
