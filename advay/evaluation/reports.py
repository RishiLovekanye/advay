"""Honest evaluation reports and model card generation for ADVAY."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from advay.core import (
    AcuityLabelSchema,
    DeteriorationLabelSchema,
    FeatureSpec,
    RunManifest,
    TaskType,
)
from advay.preprocessing import compute_missingness_profile, extract_feature_frame

EXPERIMENTAL_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical "
    "recommendation. Requires explicit human oversight."
)

EXCESSIVE_MISSINGNESS_THRESHOLD = 0.95


class AcuityEvaluationReport(BaseModel):
    """Evaluation report for ADVAY ACUITY (5-level multiclass)."""

    task: Literal[TaskType.ACUITY] = TaskType.ACUITY
    run_id: str
    split_name: str
    n_samples: int
    is_synthetic_data: bool = True
    outcome_validation_status: str = "synthetic_proxy"
    accuracy: float
    macro_f1: float
    weighted_f1: float
    quadratic_weighted_kappa: float
    class_distribution: dict[str, int]
    per_class_recall: dict[str, float]
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    missingness_profile: dict[str, float]
    excessive_missingness_features: list[str] = Field(default_factory=list)
    subgroup_metrics: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)
    evaluation_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = EXPERIMENTAL_DISCLAIMER


class DeteriorationEvaluationReport(BaseModel):
    """Evaluation report for ADVAY DETERIORATION (24h binary outcome)."""

    task: Literal[TaskType.DETERIORATION] = TaskType.DETERIORATION
    run_id: str
    split_name: str
    n_samples: int
    is_synthetic_data: bool = True
    outcome_validation_status: str = "synthetic_proxy"
    positive_rate: float
    class_distribution: dict[str, int]
    auroc: float | None
    auprc: float | None
    brier_score: float | None
    expected_calibration_error: float | None
    per_class_metrics: dict[str, dict[str, float]]
    missingness_profile: dict[str, float]
    excessive_missingness_features: list[str] = Field(default_factory=list)
    subgroup_metrics: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)
    evaluation_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = EXPERIMENTAL_DISCLAIMER


def _compute_ece(y_true: NDArray[np.int_], y_prob: NDArray[np.float64], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y_true)
    if total == 0:
        return 0.0
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        mask = (y_prob >= low) & (y_prob <= high if high == 1.0 else y_prob < high)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / total) * abs(acc - conf)
    return round(float(ece), 6)


def _compute_per_class_metrics(
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_],
    labels: list[int],
) -> tuple[dict[str, int], dict[str, dict[str, float]]]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    dist: dict[str, int] = {}
    metrics: dict[str, dict[str, float]] = {}
    for idx, lbl in enumerate(labels):
        key = str(lbl)
        dist[key] = int(sup[idx])
        metrics[key] = {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": float(sup[idx]),
        }
    return dist, metrics


def _compute_subgroup_metrics(
    eval_df: pd.DataFrame,
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_],
    subgroup_col: str = "sex_at_birth",
) -> dict[str, dict[str, float | int | None]]:
    if subgroup_col not in eval_df.columns:
        return {}
    out: dict[str, dict[str, float | int | None]] = {}
    series = eval_df[subgroup_col].fillna("__MISSING__").astype(str)
    for val in sorted(series.unique()):
        mask = (series == val).to_numpy()
        n = int(mask.sum())
        out[val] = {
            "n_samples": n,
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 6) if n else None,
            "positive_or_mean_target": round(float(y_true[mask].mean()), 6) if n else None,
        }
    return out


def _excessive_missingness_warnings(
    missingness: dict[str, float],
) -> tuple[list[str], list[str]]:
    excessive = sorted(
        k for k, v in missingness.items() if v >= EXCESSIVE_MISSINGNESS_THRESHOLD
    )
    warnings: list[str] = []
    if excessive:
        warnings.append(
            f"Features with >= {int(EXCESSIVE_MISSINGNESS_THRESHOLD * 100)}% missingness "
            f"in evaluated split: {excessive}"
        )
    return excessive, warnings


def evaluate_acuity_model(
    pipeline: Pipeline,
    eval_df: pd.DataFrame,
    feature_specs: list[FeatureSpec],
    run_id: str,
    split_name: str = "test",
    label_schema: AcuityLabelSchema | None = None,
    is_synthetic_data: bool = True,
    outcome_validation_status: str = "synthetic_proxy",
) -> AcuityEvaluationReport:
    """Evaluate a trained ADVAY ACUITY pipeline on a held-out split."""
    schema = label_schema or AcuityLabelSchema()
    x_eval = extract_feature_frame(eval_df, feature_specs)
    y_true = eval_df[schema.label_column].to_numpy(dtype=int)
    y_pred = pipeline.predict(x_eval).astype(int)

    labels = list(schema.allowed_classes)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    dist, per_class = _compute_per_class_metrics(y_true, y_pred, labels)
    missingness = compute_missingness_profile(x_eval, [f.name for f in feature_specs])
    excessive, warnings = _excessive_missingness_warnings(missingness)

    return AcuityEvaluationReport(
        run_id=run_id,
        split_name=split_name,
        n_samples=len(eval_df),
        is_synthetic_data=is_synthetic_data,
        outcome_validation_status=outcome_validation_status,
        accuracy=round(float(accuracy_score(y_true, y_pred)), 6),
        macro_f1=round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        weighted_f1=round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        quadratic_weighted_kappa=round(
            float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")), 6
        ),
        class_distribution=dist,
        per_class_recall={
            str(lbl): round(float(r), 6) for lbl, r in zip(labels, recalls, strict=True)
        },
        per_class_metrics=per_class,
        confusion_matrix=cm.tolist(),
        missingness_profile=missingness,
        excessive_missingness_features=excessive,
        subgroup_metrics=_compute_subgroup_metrics(eval_df, y_true, y_pred),
        evaluation_warnings=warnings,
    )


def evaluate_deterioration_model(
    pipeline: Pipeline,
    eval_df: pd.DataFrame,
    feature_specs: list[FeatureSpec],
    run_id: str,
    split_name: str = "test",
    label_schema: DeteriorationLabelSchema | None = None,
    is_synthetic_data: bool = True,
    outcome_validation_status: str = "synthetic_proxy",
) -> DeteriorationEvaluationReport:
    """Evaluate a trained ADVAY DETERIORATION pipeline on a held-out split."""
    schema = label_schema or DeteriorationLabelSchema()
    x_eval = extract_feature_frame(eval_df, feature_specs)
    y_true = eval_df[schema.label_column].to_numpy(dtype=int)
    probs = pipeline.predict_proba(x_eval)[:, 1].astype(float)
    y_pred = (probs >= 0.5).astype(int)

    missingness = compute_missingness_profile(x_eval, [f.name for f in feature_specs])
    excessive, warnings = _excessive_missingness_warnings(missingness)
    dist, per_class = _compute_per_class_metrics(y_true, y_pred, [0, 1])

    unique_classes = np.unique(y_true)
    if len(unique_classes) > 1:
        auroc: float | None = round(float(roc_auc_score(y_true, probs)), 6)
        auprc: float | None = round(float(average_precision_score(y_true, probs)), 6)
        brier: float | None = round(float(brier_score_loss(y_true, probs)), 6)
        ece: float | None = _compute_ece(y_true, probs)
    else:
        auroc = None
        auprc = None
        brier = None
        ece = None
        warnings.append(
            "Calibration and discrimination metrics omitted: "
            "evaluation split contains only one class."
        )

    return DeteriorationEvaluationReport(
        run_id=run_id,
        split_name=split_name,
        n_samples=len(eval_df),
        is_synthetic_data=is_synthetic_data,
        outcome_validation_status=outcome_validation_status,
        positive_rate=round(float(y_true.mean()), 6),
        class_distribution=dist,
        auroc=auroc,
        auprc=auprc,
        brier_score=brier,
        expected_calibration_error=ece,
        per_class_metrics=per_class,
        missingness_profile=missingness,
        excessive_missingness_features=excessive,
        subgroup_metrics=_compute_subgroup_metrics(eval_df, y_true, y_pred),
        evaluation_warnings=warnings,
    )


def generate_model_card_markdown(
    report: AcuityEvaluationReport | DeteriorationEvaluationReport,
    manifest: RunManifest,
) -> str:
    """Generate a transparent, non-clinical research Model Card in Markdown."""
    lines = [
        f"# ADVAY Model Card — {manifest.task.value.upper()} (`{manifest.run_id}`)",
        "",
        f"> **{EXPERIMENTAL_DISCLAIMER}**",
        "",
        "## Model & Run Metadata",
        f"- **Task**: `{manifest.task.value}`",
        f"- **Model**: `{manifest.model_name}`",
        f"- **Seed**: `{manifest.seed}`",
        f"- **Config Hash**: `{manifest.config_hash}`",
        f"- **Split Strategy**: `{manifest.split_strategy.value}` "
        f"(train={manifest.train_count}, val={manifest.val_count}, test={manifest.test_count}, "
        f"temporal_dropped={manifest.temporal_dropped_encounters})",
        f"- **Validation Selection**: `{manifest.val_selection_metric}` = "
        f"`{manifest.val_selection_score}`",
        "",
        "## Dataset Provenance & Outcome Status",
        (
            f"- **Dataset ID**: `{manifest.dataset_card.dataset_id}` "
            f"(`{manifest.dataset_card.dataset_version}`)"
        ),
        f"- **Synthetic Data**: `{manifest.dataset_card.is_synthetic}`",
        (
            "- **Outcome Validation Status**: "
            f"`{manifest.dataset_card.outcome_validation_status.value}`"
        ),
        f"- **License**: `{manifest.dataset_card.license_name}`",
        f"- **Documentation**: `{manifest.dataset_card.documentation_uri}`",
        "",
        "## Evaluation Summary",
        f"- **Split**: `{report.split_name}` (`n={report.n_samples}`)",
        f"- **Class Distribution**: `{report.class_distribution}`",
    ]

    if isinstance(report, AcuityEvaluationReport):
        lines.extend(
            [
                f"- **Accuracy**: `{report.accuracy}`",
                f"- **Macro F1**: `{report.macro_f1}`",
                f"- **Weighted F1**: `{report.weighted_f1}`",
                f"- **Quadratic Weighted Kappa**: `{report.quadratic_weighted_kappa}`",
                f"- **Per-Class Metrics**: `{report.per_class_metrics}`",
            ]
        )
    else:
        lines.extend(
            [
                f"- **Positive Rate**: `{report.positive_rate}`",
                f"- **AUROC**: `{report.auroc}`",
                f"- **AUPRC**: `{report.auprc}`",
                f"- **Brier Score**: `{report.brier_score}`",
                f"- **Expected Calibration Error (ECE)**: `{report.expected_calibration_error}`",
                f"- **Per-Class Metrics**: `{report.per_class_metrics}`",
            ]
        )

    if report.evaluation_warnings:
        lines.extend(
            [
                "",
                "## Evaluation Warnings",
                *[f"- {w}" for w in report.evaluation_warnings],
            ]
        )

    if report.subgroup_metrics:
        lines.extend(
            [
                "",
                "## Subgroup Metrics (`sex_at_birth`)",
                *[f"- `{k}`: `{v}`" for k, v in report.subgroup_metrics.items()],
            ]
        )

    lines.extend(
        [
            "",
            "## Missingness Profile (Evaluated Split)",
            *[f"- `{k}`: `{v:.4f}`" for k, v in report.missingness_profile.items()],
            "",
            "## Intended Use & Limitations",
            "- Educational and software-engineering research prototype only.",
            "- Not validated for clinical triage, diagnosis, or operational deployment.",
            "- Human oversight is mandatory for all downstream reviews.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_evaluation_bundle(
    artifact_dir: Path,
    report: AcuityEvaluationReport | DeteriorationEvaluationReport,
    model_card_md: str,
) -> tuple[Path, Path]:
    """Persist evaluation_report.json and model_card.md into the run's artifact directory."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifact_dir / "evaluation_report.json"
    card_path = artifact_dir / "model_card.md"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    card_path.write_text(model_card_md, encoding="utf-8")
    return report_path, card_path
