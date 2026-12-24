"""Independent, reproducible training runners for ADVAY Acuity and Deterioration."""

from dataclasses import dataclass
from importlib.metadata import version as pkg_version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline

from advay.artifacts import ArtifactRecord, save_model_artifact
from advay.core import (
    AcuityLabelSchema,
    AdvayConfig,
    DatasetCard,
    DeteriorationLabelSchema,
    FeatureSchema,
    FeatureSpec,
    RunManifest,
    SchemaValidationError,
    TaskType,
    set_global_seed,
)
from advay.ingestion import (
    DatasetSplits,
    split_dataset,
    validate_acuity_dataset,
    validate_deterioration_dataset,
)
from advay.models import create_estimator
from advay.preprocessing import build_preprocessor, extract_feature_frame


@dataclass(frozen=True)
class TrainingResult:
    """Output bundle from an independent ADVAY training run."""

    task: TaskType
    run_id: str
    pipeline: Pipeline
    manifest: RunManifest
    artifact_record: ArtifactRecord
    splits: DatasetSplits
    feature_specs: list[FeatureSpec]


def _score_validation_split(
    task: TaskType,
    pipeline: Pipeline,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[str, float | None]:
    """Compute a validation-split selection score without touching the test split."""
    if task == TaskType.ACUITY:
        y_pred = pipeline.predict(x_val)
        score = round(float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 6)
        return "macro_f1", score
    if len(np.unique(y_val)) < 2:
        return "auprc", None
    probs = pipeline.predict_proba(x_val)[:, 1]
    return "auprc", round(float(average_precision_score(y_val, probs)), 6)


def _collect_package_versions() -> dict[str, str]:
    pkgs = ("numpy", "pandas", "scikit-learn", "joblib", "pydantic")
    return {p: pkg_version(p) for p in pkgs}


def _run_training_pipeline(
    task: TaskType,
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    feature_schema: FeatureSchema,
    label_column: str,
    model_name: str,
    config: AdvayConfig,
    run_id: str,
) -> TrainingResult:
    set_global_seed(config.seed)

    splits = split_dataset(
        df,
        strategy=config.split_strategy,
        val_size=config.val_size,
        test_size=config.test_size,
        seed=config.seed,
    )

    allowed_specs = feature_schema.allowed_for_task(task, set(df.columns))
    if not allowed_specs:
        raise ValueError(f"No allowed features present in dataset for task '{task.value}'.")

    x_train = extract_feature_frame(splits.train, allowed_specs)
    y_train = splits.train[label_column].to_numpy()
    if len(np.unique(y_train)) < 2:
        raise SchemaValidationError(
            f"Training split for '{task.value}' contains only a single class; "
            "refusing to train a degenerate model."
        )

    _, class_counts = np.unique(y_train, return_counts=True)
    can_calibrate = config.calibrate_probabilities and int(np.min(class_counts)) >= 3

    preprocessor = build_preprocessor(allowed_specs)
    estimator = create_estimator(
        task=task,
        model_name=model_name,
        seed=config.seed,
        calibrate=can_calibrate,
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])
    pipeline.fit(x_train, y_train)

    x_val = extract_feature_frame(splits.val, allowed_specs)
    y_val = splits.val[label_column].to_numpy()
    val_metric, val_score = _score_validation_split(task, pipeline, x_val, y_val)

    manifest = RunManifest(
        run_id=run_id,
        task=task,
        model_name=model_name,
        seed=config.seed,
        config_hash=config.config_hash(),
        dataset_card=dataset_card,
        feature_names=[f.name for f in allowed_specs],
        split_strategy=config.split_strategy,
        train_count=len(splits.train),
        val_count=len(splits.val),
        test_count=len(splits.test),
        temporal_dropped_encounters=splits.dropped_count,
        val_selection_metric=val_metric,
        val_selection_score=val_score,
        package_versions=_collect_package_versions(),
    )

    artifact_record = save_model_artifact(
        artifact_root=config.artifact_root,
        task=task,
        run_id=run_id,
        model_obj=pipeline,
        manifest=manifest,
    )

    return TrainingResult(
        task=task,
        run_id=run_id,
        pipeline=pipeline,
        manifest=manifest,
        artifact_record=artifact_record,
        splits=splits,
        feature_specs=allowed_specs,
    )


def train_acuity_model(
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    feature_schema: FeatureSchema,
    model_name: str = "logistic_regression",
    config: AdvayConfig | None = None,
    run_id: str = "acuity-run-001",
    label_schema: AcuityLabelSchema | None = None,
) -> TrainingResult:
    """Validate, split, and train an independent ADVAY ACUITY model."""
    cfg = config or AdvayConfig()
    schema = label_schema or AcuityLabelSchema()
    validate_acuity_dataset(
        df,
        dataset_card=dataset_card,
        feature_schema=feature_schema,
        label_schema=schema,
        allow_real_patient_data=cfg.allow_real_patient_data,
    )
    return _run_training_pipeline(
        task=TaskType.ACUITY,
        df=df,
        dataset_card=dataset_card,
        feature_schema=feature_schema,
        label_column=schema.label_column,
        model_name=model_name,
        config=cfg,
        run_id=run_id,
    )


def train_deterioration_model(
    df: pd.DataFrame,
    dataset_card: DatasetCard,
    feature_schema: FeatureSchema,
    model_name: str = "logistic_regression",
    config: AdvayConfig | None = None,
    run_id: str = "deterioration-run-001",
    label_schema: DeteriorationLabelSchema | None = None,
) -> TrainingResult:
    """Validate, split, and train an independent ADVAY DETERIORATION model."""
    cfg = config or AdvayConfig()
    schema = label_schema or DeteriorationLabelSchema()
    validate_deterioration_dataset(
        df,
        dataset_card=dataset_card,
        feature_schema=feature_schema,
        label_schema=schema,
        allow_real_patient_data=cfg.allow_real_patient_data,
    )
    return _run_training_pipeline(
        task=TaskType.DETERIORATION,
        df=df,
        dataset_card=dataset_card,
        feature_schema=feature_schema,
        label_column=schema.label_column,
        model_name=model_name,
        config=cfg,
        run_id=run_id,
    )


def select_best_model_on_validation(results: list[TrainingResult]) -> TrainingResult:
    """Select the highest-scoring candidate model on the validation split."""
    if not results:
        raise ValueError("Cannot select best model from an empty candidate list.")
    scored = [
        r for r in results if r.manifest.val_selection_score is not None
    ]
    if not scored:
        return results[0]
    return max(scored, key=lambda r: float(r.manifest.val_selection_score or 0.0))
