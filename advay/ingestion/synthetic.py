"""Synthetic research dataset generators for ADVAY Acuity and Deterioration.

These generators produce purely synthetic, non-clinical data for software
testing, pipeline verification, and educational research only.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from advay.core import (
    CollectionPhase,
    DatasetCard,
    FeatureDtype,
    FeatureSchema,
    FeatureSpec,
)


def default_feature_schema(
    include_symptoms: bool = True,
    include_history: bool = True,
    include_assessment: bool = True,
) -> FeatureSchema:
    """Build a documented FeatureSchema with explicit provenance and phase boundaries."""
    features = [
        FeatureSpec(
            name="age_years",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthetic_demographics.age_years",
            unit="years",
            physical_bounds=(0.0, 120.0),
        ),
        FeatureSpec(
            name="sex_at_birth",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="synthetic_demographics.sex_at_birth",
        ),
        FeatureSpec(
            name="heart_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthetic_triage_vitals.heart_rate",
            unit="bpm",
            physical_bounds=(20.0, 260.0),
        ),
        FeatureSpec(
            name="systolic_bp",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthetic_triage_vitals.systolic_bp",
            unit="mmHg",
            physical_bounds=(40.0, 280.0),
        ),
        FeatureSpec(
            name="respiratory_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthetic_triage_vitals.respiratory_rate",
            unit="breaths/min",
            physical_bounds=(4.0, 60.0),
        ),
        FeatureSpec(
            name="temperature_c",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthetic_triage_vitals.temperature_c",
            unit="C",
            physical_bounds=(30.0, 44.0),
        ),
        FeatureSpec(
            name="spo2_pct",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="synthetic_triage_vitals.spo2_pct",
            unit="%",
            physical_bounds=(50.0, 100.0),
        ),
    ]
    if include_symptoms:
        features.extend(
            [
                FeatureSpec(
                    name="chief_complaint_group",
                    dtype=FeatureDtype.CATEGORICAL,
                    collection_phase=CollectionPhase.TRIAGE_INITIAL,
                    provenance="synthetic_triage_symptoms.chief_complaint_group",
                ),
                FeatureSpec(
                    name="pain_score",
                    dtype=FeatureDtype.NUMERIC,
                    collection_phase=CollectionPhase.TRIAGE_INITIAL,
                    provenance="synthetic_triage_symptoms.pain_score",
                    unit="0-10",
                    physical_bounds=(0.0, 10.0),
                ),
            ]
        )
    if include_history:
        features.extend(
            [
                FeatureSpec(
                    name="hx_cardiovascular",
                    dtype=FeatureDtype.BOOLEAN,
                    collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
                    provenance="synthetic_history.hx_cardiovascular",
                ),
                FeatureSpec(
                    name="hx_respiratory",
                    dtype=FeatureDtype.BOOLEAN,
                    collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
                    provenance="synthetic_history.hx_respiratory",
                ),
            ]
        )
    if include_assessment:
        features.append(
            FeatureSpec(
                name="altered_mental_status_flag",
                dtype=FeatureDtype.BOOLEAN,
                collection_phase=CollectionPhase.ASSESSMENT_INITIAL,
                provenance="synthetic_initial_assessment.altered_mental_status_flag",
            )
        )
    return FeatureSchema(features=features)


def _generate_base_encounters(
    n_encounters: int,
    rng: np.random.Generator,
    include_symptoms: bool,
    include_history: bool,
) -> pd.DataFrame:
    n_patients = max(1, int(n_encounters * 0.72))
    patient_ids = rng.choice([f"PAT-{i:05d}" for i in range(n_patients)], size=n_encounters)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    offsets = rng.uniform(0, 90 * 24, size=n_encounters)
    index_ts = [base_time + timedelta(hours=float(h)) for h in offsets]

    latent_severity = rng.normal(0.0, 1.0, size=n_encounters)

    heart_rate = np.clip(78.0 + 14.0 * latent_severity + rng.normal(0, 10, n_encounters), 35, 190)
    systolic_bp = np.clip(122.0 - 10.0 * latent_severity + rng.normal(0, 14, n_encounters), 65, 220)
    resp_rate = np.clip(16.0 + 3.5 * latent_severity + rng.normal(0, 2.5, n_encounters), 8, 45)
    temp_c = np.clip(36.8 + 0.4 * latent_severity + rng.normal(0, 0.5, n_encounters), 34.5, 41.0)
    spo2 = np.clip(
        98.0 - 1.8 * np.maximum(latent_severity, 0) + rng.normal(0, 1.2, n_encounters), 75, 100
    )

    # Preserve realistic informative missingness (never filled with normal defaults)
    hr_mask = rng.random(n_encounters) < 0.04
    temp_mask = rng.random(n_encounters) < 0.08
    spo2_mask = rng.random(n_encounters) < (0.10 - 0.04 * np.tanh(latent_severity))
    heart_rate = np.where(hr_mask, np.nan, np.round(heart_rate, 1))
    temp_c = np.where(temp_mask, np.nan, np.round(temp_c, 1))
    spo2 = np.where(spo2_mask, np.nan, np.round(spo2, 1))

    data: dict[str, object] = {
        "encounter_id": [f"ENC-{i:06d}" for i in range(n_encounters)],
        "patient_id": patient_ids,
        "index_timestamp": pd.to_datetime(index_ts, utc=True),
        "age_years": np.round(np.clip(rng.normal(48, 20, n_encounters), 18, 95), 1),
        "sex_at_birth": rng.choice(["F", "M", None], size=n_encounters, p=[0.49, 0.49, 0.02]),
        "heart_rate": heart_rate,
        "systolic_bp": np.round(systolic_bp, 1),
        "respiratory_rate": np.round(resp_rate, 1),
        "temperature_c": temp_c,
        "spo2_pct": spo2,
        "_latent": latent_severity,
    }

    if include_symptoms:
        complaints = rng.choice(
            ["chest_pain", "dyspnea", "abdominal_pain", "minor_injury", "fever", None],
            size=n_encounters,
            p=[0.18, 0.17, 0.22, 0.23, 0.15, 0.05],
        )
        pain = np.clip(
            np.round(4.0 + 1.5 * latent_severity + rng.normal(0, 2, n_encounters)), 0, 10
        )
        pain = np.where(rng.random(n_encounters) < 0.12, np.nan, pain)
        data["chief_complaint_group"] = complaints
        data["pain_score"] = pain

    if include_history:
        data["hx_cardiovascular"] = rng.random(n_encounters) < (
            0.20 + 0.10 * np.tanh(latent_severity)
        )
        data["hx_respiratory"] = rng.random(n_encounters) < 0.18

    return pd.DataFrame(data)


def generate_synthetic_acuity_dataset(
    n_encounters: int = 600,
    seed: int = 42,
    include_symptoms: bool = True,
    include_history: bool = True,
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Generate a synthetic research dataset for ADVAY ACUITY (5-level ESI-style)."""
    rng = np.random.default_rng(seed)
    df = _generate_base_encounters(
        n_encounters, rng, include_symptoms=include_symptoms, include_history=include_history
    )
    latent = df.pop("_latent").to_numpy()
    # Map latent score to 5-level acuity (1=highest, 5=lowest)
    score = latent + rng.normal(0, 0.35, size=n_encounters)
    acuity = np.select(
        [score >= 1.6, score >= 0.6, score >= -0.4, score >= -1.3],
        [1, 2, 3, 4],
        default=5,
    )
    df["acuity_level"] = acuity.astype(int)

    card = DatasetCard(
        dataset_id="synthetic_acuity_research_v1",
        dataset_version="1.0.0",
        is_synthetic=True,
        license_name="CC0-1.0-Synthetic-Research",
        documentation_uri="docs/datasets/synthetic_acuity.md",
        supports_five_level_esi=True,
        supports_24h_deterioration=False,
        notes="Synthetic non-clinical dataset for ADVAY ACUITY software verification.",
    )
    schema = default_feature_schema(
        include_symptoms=include_symptoms,
        include_history=include_history,
        include_assessment=False,
    )
    return df, card, schema


def generate_synthetic_deterioration_dataset(
    n_encounters: int = 600,
    seed: int = 42,
    include_symptoms: bool = True,
    include_history: bool = True,
) -> tuple[pd.DataFrame, DatasetCard, FeatureSchema]:
    """Generate a synthetic research dataset for ADVAY DETERIORATION (24h binary outcome)."""
    rng = np.random.default_rng(seed)
    df = _generate_base_encounters(
        n_encounters, rng, include_symptoms=include_symptoms, include_history=include_history
    )
    latent = df.pop("_latent").to_numpy()
    ams = rng.random(n_encounters) < (0.06 + 0.12 * np.maximum(latent, 0))
    df["altered_mental_status_flag"] = ams

    logits = -1.7 + 1.15 * latent + 0.9 * ams.astype(float)
    probs = 1.0 / (1.0 + np.exp(-logits))
    outcomes = (rng.random(n_encounters) < probs).astype(int)
    df["deterioration_24h"] = outcomes

    index_ts = pd.to_datetime(df["index_timestamp"], utc=True)
    outcome_ts: list[pd.Timestamp | None] = []
    obs_end_ts: list[pd.Timestamp] = []
    for ts, y in zip(index_ts, outcomes, strict=True):
        if y == 1:
            delay_hours = float(rng.uniform(0.5, 23.5))
            outcome_ts.append(ts + pd.Timedelta(hours=delay_hours))
            obs_end_ts.append(ts + pd.Timedelta(hours=24.0 + float(rng.uniform(0.0, 48.0))))
        else:
            outcome_ts.append(None)
            obs_end_ts.append(ts + pd.Timedelta(hours=24.0 + float(rng.uniform(0.5, 72.0))))

    df["outcome_timestamp"] = pd.to_datetime(pd.Series(outcome_ts), utc=True)
    df["observation_end_timestamp"] = pd.to_datetime(pd.Series(obs_end_ts), utc=True)

    card = DatasetCard(
        dataset_id="synthetic_deterioration_research_v1",
        dataset_version="1.0.0",
        is_synthetic=True,
        license_name="CC0-1.0-Synthetic-Research",
        documentation_uri="docs/datasets/synthetic_deterioration.md",
        supports_five_level_esi=False,
        supports_24h_deterioration=True,
        notes="Synthetic non-clinical dataset for ADVAY DETERIORATION software verification.",
    )
    schema = default_feature_schema(
        include_symptoms=include_symptoms,
        include_history=include_history,
        include_assessment=True,
    )
    return df, card, schema
