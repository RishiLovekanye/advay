"""Unit and integrity tests for preprocessing and artifact store."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from advay.artifacts import load_model_artifact, save_model_artifact
from advay.core import (
    ArtifactIntegrityError,
    CollectionPhase,
    DatasetCard,
    FeatureDtype,
    FeatureSpec,
    RunManifest,
    SplitStrategy,
    TaskType,
)
from advay.preprocessing import build_preprocessor, compute_missingness_profile


def test_preprocessor_preserves_missingness_indicators_and_fits_train_only() -> None:
    specs = [
        FeatureSpec(
            name="heart_rate",
            dtype=FeatureDtype.NUMERIC,
            collection_phase=CollectionPhase.TRIAGE_INITIAL,
            provenance="vitals",
        ),
        FeatureSpec(
            name="sex_at_birth",
            dtype=FeatureDtype.CATEGORICAL,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="demographics",
        ),
        FeatureSpec(
            name="hx_cardiovascular",
            dtype=FeatureDtype.BOOLEAN,
            collection_phase=CollectionPhase.DEMOGRAPHICS_STATIC,
            provenance="history",
        ),
    ]
    train_df = pd.DataFrame(
        {
            "heart_rate": [70.0, 80.0, 90.0, np.nan],
            "sex_at_birth": ["F", "M", "F", None],
            "hx_cardiovascular": [True, False, None, True],
        }
    )
    test_df = pd.DataFrame(
        {
            "heart_rate": [np.nan, 110.0],
            "sex_at_birth": ["UNKNOWN_CAT", "M"],
            "hx_cardiovascular": [None, False],
        }
    )

    pre = build_preprocessor(specs)
    x_train = pre.fit_transform(train_df)
    x_test = pre.transform(test_df)

    names = list(pre.get_feature_names_out())
    assert any("missingindicator" in n for n in names)
    assert x_train.shape[1] == x_test.shape[1]
    assert not np.isnan(x_test).any()

    profile = compute_missingness_profile(train_df, ["heart_rate", "sex_at_birth"])
    assert profile["heart_rate"] == 0.25
    assert profile["sex_at_birth"] == 0.25


def test_artifact_store_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    pipe = Pipeline([("clf", LogisticRegression())])
    x = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]])
    y = np.array([0, 1, 0, 1])
    pipe.fit(x, y)

    manifest = RunManifest(
        run_id="run-001",
        task=TaskType.DETERIORATION,
        model_name="logistic_regression",
        seed=42,
        config_hash="abcd1234",
        dataset_card=DatasetCard(
            dataset_id="syn",
            dataset_version="1.0",
            is_synthetic=True,
            license_name="CC0",
            documentation_uri="docs/syn.md",
            supports_24h_deterioration=True,
        ),
        feature_names=["f1", "f2"],
        split_strategy=SplitStrategy.PATIENT_GROUP,
        train_count=4,
        val_count=1,
        test_count=1,
        package_versions={"scikit-learn": "test"},
    )

    rec = save_model_artifact(tmp_path, TaskType.DETERIORATION, "run-001", pipe, manifest)
    loaded, loaded_manifest, sha = load_model_artifact(rec.artifact_dir, expected_root=tmp_path)
    assert sha == rec.sha256
    assert loaded_manifest.run_id == "run-001"
    assert np.array_equal(loaded.predict(x), pipe.predict(x))

    # Tamper with model.joblib and confirm load fails before joblib.load
    rec.model_path.write_bytes(b"corrupted-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        load_model_artifact(rec.artifact_dir, expected_root=tmp_path)

    # Path outside expected_root must fail
    with pytest.raises(ArtifactIntegrityError, match="outside expected root"):
        load_model_artifact(rec.artifact_dir, expected_root=tmp_path / "other_root")


def test_artifact_store_hmac_signing_and_verification(tmp_path: Path) -> None:
    pipe = Pipeline([("clf", LogisticRegression())])
    x = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]])
    y = np.array([0, 1, 0, 1])
    pipe.fit(x, y)

    manifest = RunManifest(
        run_id="run-signed",
        task=TaskType.DETERIORATION,
        model_name="logistic_regression",
        seed=42,
        config_hash="abcd1234",
        dataset_card=DatasetCard(
            dataset_id="syn",
            dataset_version="1.0",
            is_synthetic=True,
            license_name="CC0",
            documentation_uri="docs/syn.md",
            supports_24h_deterioration=True,
        ),
        feature_names=["f1", "f2"],
        split_strategy=SplitStrategy.PATIENT_GROUP,
        train_count=4,
        val_count=1,
        test_count=1,
        package_versions={"scikit-learn": "test"},
    )

    # Signed artifact loads with matching key and fails with wrong key
    rec = save_model_artifact(
        tmp_path, TaskType.DETERIORATION, "run-signed", pipe, manifest, signing_key=b"secret-key"
    )
    assert rec.signed is True
    loaded, _, _ = load_model_artifact(
        rec.artifact_dir, expected_root=tmp_path, signing_key=b"secret-key", require_signature=True
    )
    assert np.array_equal(loaded.predict(x), pipe.predict(x))

    with pytest.raises(ArtifactIntegrityError, match="HMAC-SHA256"):
        load_model_artifact(
            rec.artifact_dir,
            expected_root=tmp_path,
            signing_key=b"wrong-key",
            require_signature=True,
        )

    # Unsigned artifact fails when require_signature=True
    rec_unsigned = save_model_artifact(
        tmp_path, TaskType.DETERIORATION, "run-unsigned", pipe, manifest
    )
    assert rec_unsigned.signed is False
    with pytest.raises(ArtifactIntegrityError, match="signature"):
        load_model_artifact(
            rec_unsigned.artifact_dir,
            expected_root=tmp_path,
            signing_key=b"secret-key",
            require_signature=True,
        )
