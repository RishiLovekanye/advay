"""ADVAY Text Intelligence: TF-IDF natural-language symptom classification baselines.

Uses normalized-text group splitting on `Symptom2Disease.csv` so duplicate texts
never leak across train, validation, and test splits.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from advay.artifacts.store import compute_sha256
from advay.ml.schemas import (
    EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE,
    ConversationalModelManifest,
)

TEXT_MODELS: tuple[str, ...] = (
    "dummy_most_frequent",
    "tfidf_logistic_regression",
    "tfidf_linear_svm",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def split_by_normalized_text(
    texts: list[str],
    labels: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group split so duplicate texts never appear across train/val/test."""
    groups = np.asarray([_normalize_text(t) for t in texts])
    idx_all = np.arange(len(texts))
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv_idx, test_idx = next(gss_test.split(idx_all, labels, groups=groups))

    rel_val = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_rel, val_rel = next(gss_val.split(tv_idx, labels[tv_idx], groups=groups[tv_idx]))
    return tv_idx[tr_rel], tv_idx[val_rel], test_idx


def _make_text_pipeline(model_name: str, seed: int) -> Pipeline:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)
    if model_name == "dummy_most_frequent":
        return Pipeline([("tfidf", vec), ("clf", DummyClassifier(strategy="most_frequent"))])
    if model_name == "tfidf_logistic_regression":
        return Pipeline(
            [
                ("tfidf", vec),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
                ),
            ]
        )
    if model_name == "tfidf_linear_svm":
        return Pipeline(
            [
                ("tfidf", vec),
                ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=seed)),
            ]
        )
    raise ValueError(f"Unknown text model '{model_name}'. Available: {TEXT_MODELS}")


def _write_text_model_card(
    card_path: Path,
    manifest: ConversationalModelManifest,
    metrics: dict[str, Any],
) -> None:
    lines = [
        f"# ADVAY Model Card — TEXT_CLASSIFIER (`{manifest.run_id}`)",
        "",
        f"> **{EXPERIMENTAL_NON_DIAGNOSTIC_NOTICE}**",
        "",
        "## Model & Provenance",
        f"- **Model**: `{manifest.model_name}` (`v{manifest.model_version}`)",
        f"- **Dataset**: `{manifest.dataset_id}` (SHA-256: `{manifest.dataset_sha256[:16]}…`)",
        f"- **Split Strategy**: `{manifest.split_strategy}` "
        f"(train={manifest.train_count}, val={manifest.val_count}, test={manifest.test_count})",
        f"- **Validation Selection**: `{manifest.val_selection_metric}` = "
        f"`{manifest.val_selection_score}`",
        f"- **Classes**: `{len(manifest.class_labels)}`",
        "",
        "## Test-Split Evaluation Metrics",
        f"- **Macro F1**: `{metrics['macro_f1']}`",
        f"- **Weighted F1**: `{metrics['weighted_f1']}`",
        f"- **Balanced Accuracy**: `{metrics['balanced_accuracy']}`",
        f"- **Fit Seconds**: `{metrics['fit_seconds']}`",
        "",
        "## Key Limitations",
        "- Only 50 examples per disease class (`1,200` rows total across 24 classes).",
        "- Insufficient sample size to generalize to real-world patient conversations.",
        "- Uncalibrated scores must NOT be presented as clinical probabilities.",
    ]
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_evaluate_text_models(
    csv_path: Path = Path("datasets/raw/Symptom2Disease.csv"),
    artifact_root: Path = Path("artifacts_store/text_classifier"),
    reports_dir: Path = Path("docs/model_cards"),
    models: tuple[str, ...] = TEXT_MODELS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train, evaluate, verify, and save candidate TF-IDF text classifier artifacts."""
    df = pd.read_csv(csv_path)
    dataset_sha = _sha256_file(csv_path)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).to_numpy()

    train_idx, val_idx, test_idx = split_by_normalized_text(texts, labels, seed=seed)
    x_train = [texts[i] for i in train_idx]
    y_train = labels[train_idx]
    x_val = [texts[i] for i in val_idx]
    y_val = labels[val_idx]
    x_test = [texts[i] for i in test_idx]
    y_test = labels[test_idx]
    class_labels = sorted(set(y_train.tolist()))

    results: list[dict[str, Any]] = []
    for model_name in models:
        run_id = f"text-{model_name}-v1"
        pipe = _make_text_pipeline(model_name, seed)
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        fit_secs = round(time.perf_counter() - t0, 3)

        val_pred = pipe.predict(x_val)
        val_macro_f1 = round(float(f1_score(y_val, val_pred, average="macro", zero_division=0)), 6)

        test_pred = pipe.predict(x_test)
        macro_f1 = round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 6)
        weighted_f1 = round(
            float(f1_score(y_test, test_pred, average="weighted", zero_division=0)), 6
        )
        bal_acc = round(float(balanced_accuracy_score(y_test, test_pred)), 6)
        per_class = classification_report(y_test, test_pred, output_dict=True, zero_division=0)

        run_dir = artifact_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "model.joblib"
        joblib.dump(pipe, model_path)
        model_sha = compute_sha256(model_path)

        manifest = ConversationalModelManifest(
            run_id=run_id,
            task="text_classifier",
            model_name=model_name,
            dataset_id="symptom2disease_nlp_v1",
            dataset_sha256=dataset_sha,
            feature_names=["text"],
            class_labels=class_labels,
            seed=seed,
            split_strategy="normalized_text_group_split",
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
        _write_text_model_card(reports_dir / f"{run_id}.md", manifest, metrics)
        results.append(
            {
                "run_id": run_id,
                "model_name": model_name,
                "val_macro_f1": val_macro_f1,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "balanced_accuracy": bal_acc,
                "fit_seconds": fit_secs,
                "sha256": model_sha[:16],
            }
        )

    return results
