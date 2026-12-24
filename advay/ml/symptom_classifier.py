"""ADVAY Symptom Intelligence: structured 230-symptom multi-class baselines.

Trains independently testable scikit-learn baselines on `Diseases_and_Symptoms_dataset.csv`
using conflict-aware vector-hash group splitting so identical binary symptom vectors
never leak across train, validation, and test sets.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

from advay.artifacts.store import compute_sha256
from advay.ml.schemas import (
    EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE,
    ConversationalModelManifest,
)

SYMPTOM_MODELS: tuple[str, ...] = (
    "dummy_most_frequent",
    "logistic_regression",
    "linear_svm",
    "random_forest",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _vector_hashes(x: np.ndarray) -> np.ndarray:
    """Hash each binary feature row deterministically for group splitting."""
    return np.asarray([hashlib.blake2b(row.tobytes(), digest_size=8).digest() for row in x])


def split_by_vector_hash(
    x: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(train_idx, val_idx, test_idx)` with zero shared symptom vectors."""
    groups = _vector_hashes(x)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(x, y, groups=groups))

    rel_val = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_rel, val_rel = next(
        gss_val.split(x[train_val_idx], y[train_val_idx], groups=groups[train_val_idx])
    )
    return train_val_idx[tr_rel], train_val_idx[val_rel], test_idx


def _make_symptom_estimator(model_name: str, seed: int) -> Any:
    if model_name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=300, C=1.0, random_state=seed)
    if model_name == "linear_svm":
        return LinearSVC(C=0.5, random_state=seed, max_iter=2000)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=32,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown symptom model '{model_name}'. Available: {SYMPTOM_MODELS}")


def _write_model_card(
    card_path: Path,
    manifest: ConversationalModelManifest,
    metrics: dict[str, Any],
) -> None:
    lines = [
        f"# ADVAY Model Card — SYMPTOM_CLASSIFIER (`{manifest.run_id}`)",
        "",
        f"> **{EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE}**",
        "",
        "## Model & Provenance",
        f"- **Model**: `{manifest.model_name}` (`v{manifest.model_version}`)",
        f"- **Dataset**: `{manifest.dataset_id}` (SHA-256: `{manifest.dataset_sha256[:16]}…`)",
        f"- **Split Strategy**: `{manifest.split_strategy}` "
        f"(train={manifest.train_count:,}, val={manifest.val_count:,}, "
        f"test={manifest.test_count:,})",
        f"- **Validation Selection**: `{manifest.val_selection_metric}` = "
        f"`{manifest.val_selection_score}`",
        f"- **Calibrated Probabilities**: `{manifest.is_calibrated}`",
        f"- **Classes / Features**: `{len(manifest.class_labels)}` / "
        f"`{len(manifest.feature_names)}`",
        "",
        "## Test-Split Evaluation Metrics",
        f"- **Macro F1**: `{metrics['macro_f1']}`",
        f"- **Weighted F1**: `{metrics['weighted_f1']}`",
        f"- **Balanced Accuracy**: `{metrics['balanced_accuracy']}`",
        f"- **Conflict-Vector Slice Accuracy**: `{metrics['conflict_slice_accuracy']}` "
        f"(n={metrics['conflict_slice_n']})",
        f"- **OOD All-Zero Vector Flagged**: `{metrics['ood_all_zero_top_label']}` "
        f"(top score `{metrics['ood_all_zero_top_score']}` — must be treated as OOD in inference)",
        f"- **Fit Seconds**: `{metrics['fit_seconds']}`",
        "",
        "## Key Limitations",
        "- Upstream dataset publisher/license is unverified.",
        "- All 100 diseases overlap with `symptomssingle.csv` "
        "(potential shared synthetic generator).",
        "- 4,046 unique identical symptom vectors carry conflicting labels; macro F1 reflects "
        "irreducible Bayes noise under exact vector-grouped splitting.",
        "- Uncalibrated scores must NOT be presented as disease probabilities.",
    ]
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_evaluate_symptom_models(
    csv_path: Path = Path("datasets/raw/Diseases_and_Symptoms_dataset.csv"),
    artifact_root: Path = Path("artifacts_store/symptom_classifier"),
    reports_dir: Path = Path("docs/model_cards"),
    models: tuple[str, ...] = SYMPTOM_MODELS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train, evaluate, verify, and save candidate symptom classifier artifacts."""
    df = pd.read_csv(csv_path)
    dataset_sha = _sha256_file(csv_path)
    label_col = str(df.columns[0])
    feature_cols = [str(c) for c in df.columns[1:]]

    x = df[feature_cols].to_numpy(dtype=np.uint8)
    y = df[label_col].astype(str).to_numpy()
    train_idx, val_idx, test_idx = split_by_vector_hash(x, y, seed=seed)

    # Identify conflicting vectors inside the test split for transparent slice evaluation
    test_dup_mask = df.iloc[test_idx].duplicated(subset=feature_cols, keep=False)
    test_conflict_mask = (
        df.iloc[test_idx][test_dup_mask]
        .groupby(feature_cols)[label_col]
        .transform("nunique")
        .gt(1)
        .reindex(df.iloc[test_idx].index, fill_value=False)
        .to_numpy()
    )

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    x_test, y_test = x[test_idx], y[test_idx]
    class_labels = sorted(set(y_train.tolist()))

    results: list[dict[str, Any]] = []
    for model_name in models:
        run_id = f"symptom-{model_name}-v1"
        est = _make_symptom_estimator(model_name, seed)
        t0 = time.perf_counter()
        est.fit(x_train, y_train)
        fit_secs = round(time.perf_counter() - t0, 2)

        y_val_pred = est.predict(x_val)
        val_macro_f1 = round(
            float(f1_score(y_val, y_val_pred, average="macro", zero_division=0)), 6
        )

        y_test_pred = est.predict(x_test)
        macro_f1 = round(float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)), 6)
        weighted_f1 = round(
            float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)), 6
        )
        bal_acc = round(float(balanced_accuracy_score(y_test, y_test_pred)), 6)

        conflict_n = int(test_conflict_mask.sum())
        conflict_acc = (
            round(float((y_test_pred[test_conflict_mask] == y_test[test_conflict_mask]).mean()), 6)
            if conflict_n > 0
            else None
        )

        # OOD sanity check on an all-zero vector
        zero_vec = np.zeros((1, len(feature_cols)), dtype=np.uint8)
        ood_label = str(est.predict(zero_vec)[0])
        if hasattr(est, "predict_proba"):
            ood_score = round(float(np.max(est.predict_proba(zero_vec)[0])), 4)
        elif hasattr(est, "decision_function"):
            raw = est.decision_function(zero_vec)[0]
            shifted = np.exp(raw - np.max(raw))
            ood_score = round(float(np.max(shifted / shifted.sum())), 4)
        else:
            ood_score = 1.0

        per_class = classification_report(
            y_test, y_test_pred, output_dict=True, zero_division=0
        )

        run_dir = artifact_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "model.joblib"
        joblib.dump(est, model_path)
        model_sha = compute_sha256(model_path)

        manifest = ConversationalModelManifest(
            run_id=run_id,
            task="symptom_classifier",
            model_name=model_name,
            dataset_id="diseases_and_symptoms_structured_v1",
            dataset_sha256=dataset_sha,
            feature_names=feature_cols,
            class_labels=class_labels,
            seed=seed,
            split_strategy="vector_hash_group_split",
            train_count=len(train_idx),
            val_count=len(val_idx),
            test_count=len(test_idx),
            val_selection_metric="macro_f1",
            val_selection_score=val_macro_f1,
            is_calibrated=False,
            package_versions={"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
            extra={"fit_seconds": fit_secs},
        )
        metrics: dict[str, Any] = {
            "run_id": run_id,
            "model_name": model_name,
            "val_macro_f1": val_macro_f1,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "balanced_accuracy": bal_acc,
            "conflict_slice_n": conflict_n,
            "conflict_slice_accuracy": conflict_acc,
            "ood_all_zero_top_label": ood_label,
            "ood_all_zero_top_score": ood_score,
            "fit_seconds": fit_secs,
            "per_class_report": per_class,
        }
        (run_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "checksums.json").write_text(
            json.dumps({"model.joblib": model_sha}, indent=2), encoding="utf-8"
        )
        (run_dir / "evaluation_report.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        _write_model_card(reports_dir / f"{run_id}.md", manifest, metrics)
        results.append(
            {
                "run_id": run_id,
                "model_name": model_name,
                "val_macro_f1": val_macro_f1,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "balanced_accuracy": bal_acc,
                "conflict_slice_n": conflict_n,
                "conflict_slice_accuracy": conflict_acc,
                "fit_seconds": fit_secs,
                "sha256": model_sha[:16],
            }
        )

    return results
