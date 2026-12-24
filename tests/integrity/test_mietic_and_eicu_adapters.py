"""Schema-faithful fixture tests for MIETIC and eICU ingestion adapters."""

from pathlib import Path

import pandas as pd

from advay.core import OutcomeValidationStatus
from advay.ingestion import (
    load_eicu_deterioration,
    load_mietic_acuity,
    validate_acuity_dataset,
    validate_deterioration_dataset,
)


def test_load_mietic_acuity_with_schema_fixture(tmp_path: Path) -> None:
    csv_path = tmp_path / "mietic.csv"
    pd.DataFrame(
        {
            "stay_id": [101, 102, 103, 104],
            "subject_id": [1, 2, 3, 4],
            "intime": [
                "2022-01-01T01:00:00Z",
                "2022-01-01T02:00:00Z",
                "2022-01-01T03:00:00Z",
                "2022-01-01T04:00:00Z",
            ],
            "acuity": [1, 2, 3, 4],
            "acuity_corrected": [2, 2, 3, 5],
            "gender": ["F", "M", "F", "M"],
            "temperature": [98.6, 101.2, 97.8, 99.0],
            "heartrate": [110, 95, 76, 82],
            "resprate": [22, 18, 16, 16],
            "o2sat": [94, 98, 99, 97],
            "sbp": [95, 120, 130, 118],
            "dbp": [60, 75, 80, 72],
            "pain": [8, 4, 2, 0],
            "chiefcomplaint": ["Chest pain", "Fever", "Cough", "Sprain"],
        }
    ).to_csv(csv_path, index=False)

    df, card, schema = load_mietic_acuity(csv_path)
    assert len(df) == 4
    assert list(df["acuity_level"]) == [2, 2, 3, 5]
    assert card.is_synthetic is False
    assert card.outcome_validation_status == OutcomeValidationStatus.CLINICALLY_VALIDATED
    validate_acuity_dataset(df, card, schema, allow_real_patient_data=True)


def test_load_eicu_deterioration_with_schema_fixture(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "patientunitstayid": [1001, 1002, 1003, 1004],
            "uniquepid": ["p1", "p2", "p3", "p4"],
            "age": ["65", "> 89", "52", "40"],
            "gender": ["Female", "Male", "Female", "Male"],
            "apacheadmissiondx": ["Sepsis", "Cardiac arrest", "Pneumonia", "Asthma"],
            "admissionheight": [165.0, 175.0, 160.0, 180.0],
            "admissionweight": [70.0, 80.0, 62.0, 85.0],
            "unitdischargeoffset": [300, 1800, 1600, 600],
            "unitdischargestatus": ["Expired", "Alive", "Alive", "Alive"],
        }
    ).to_csv(tmp_path / "patient.csv", index=False)

    df, card, schema = load_eicu_deterioration(tmp_path)
    # Stay 1004 (<24h and Alive) must be excluded for insufficient observation window
    assert len(df) == 3
    assert list(df["deterioration_24h"]) == [1, 0, 0]
    assert list(df["outcome_event_source"]) == [
        "eicu.patient.unitdischargestatus",
        "none",
        "none",
    ]
    assert card.is_synthetic is False
    assert card.outcome_validation_status == OutcomeValidationStatus.ENGINEERED_UNVALIDATED
    validate_deterioration_dataset(df, card, schema, allow_real_patient_data=True)
