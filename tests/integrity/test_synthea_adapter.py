"""Tests for the Synthea CSV adapter (PII stripping, pre-index conditions, 24h outcome)."""

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from advay.core import AcuityLabelSchema, SchemaValidationError
from advay.ingestion import load_synthea_deterioration_dataset, validate_deterioration_dataset


def _make_mini_synthea_zip(zip_path: Path) -> None:
    patients = pd.DataFrame(
        {
            "Id": ["P1", "P2"],
            "BIRTHDATE": ["1960-01-01", "1985-06-15"],
            "DEATHDATE": ["2026-01-02T12:00:00Z", None],
            "SSN": ["999-00-1111", "999-00-2222"],
            "FIRST": ["Alice", "Bob"],
            "LAST": ["Test", "Demo"],
            "GENDER": ["F", "M"],
        }
    )
    encounters = pd.DataFrame(
        {
            "Id": ["E1", "E2", "E3"],
            "START": [
                "2026-01-02T06:00:00Z",
                "2026-01-03T08:00:00Z",
                "2026-01-10T00:00:00Z",
            ],
            "STOP": [
                "2026-01-02T09:00:00Z",
                "2026-01-03T11:00:00Z",
                "2026-01-10T01:00:00Z",
            ],
            "PATIENT": ["P1", "P2", "P2"],
            "ENCOUNTERCLASS": ["emergency", "emergency", "wellness"],
            "REASONDESCRIPTION": ["Acute chest pain", "Minor laceration", "Checkup"],
        }
    )
    observations = pd.DataFrame(
        {
            "DATE": ["2026-01-02T06:10:00Z"],
            "PATIENT": ["P1"],
            "ENCOUNTER": ["E1"],
            "DESCRIPTION": ["Heart rate"],
            "VALUE": ["112"],
        }
    )
    conditions = pd.DataFrame(
        {
            "START": ["2020-05-01T00:00:00Z", "2026-01-05T00:00:00Z"],
            "PATIENT": ["P1", "P2"],
            "ENCOUNTER": ["E0", "E99"],
        }
    )
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, frame in [
            ("csv/patients.csv", patients),
            ("csv/encounters.csv", encounters),
            ("csv/observations.csv", observations),
            ("csv/conditions.csv", conditions),
        ]:
            buf = io.StringIO()
            frame.to_csv(buf, index=False)
            z.writestr(name, buf.getvalue())


def test_synthea_adapter_strips_pii_and_validates_deterioration(tmp_path: Path) -> None:
    zpath = tmp_path / "mini_synthea.zip"
    _make_mini_synthea_zip(zpath)

    df, card, schema = load_synthea_deterioration_dataset(zpath, dataset_id="mini_synthea")
    validate_deterioration_dataset(df, card, schema)

    assert "SSN" not in df.columns
    assert "FIRST" not in df.columns
    assert len(df) == 2
    assert df.loc[df["encounter_id"] == "E1", "deterioration_24h"].iloc[0] == 1
    assert df.loc[df["encounter_id"] == "E2", "deterioration_24h"].iloc[0] == 0
    # P2's condition on 2026-01-05 is AFTER E2 (2026-01-03), so prior_condition_count must be 0
    assert df.loc[df["encounter_id"] == "E2", "prior_condition_count"].iloc[0] == 0.0
    # E2 has no recorded heart_rate -> preserved as NaN
    assert pd.isna(df.loc[df["encounter_id"] == "E2", "heart_rate"].iloc[0])

    # Acuity must refuse Synthea because it has no 5-level ESI labels
    with pytest.raises(SchemaValidationError, match="5-level ESI"):
        AcuityLabelSchema().assert_dataset_eligible(card)
