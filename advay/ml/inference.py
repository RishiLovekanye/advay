"""Verified startup inference registry for conversational ML models."""

from __future__ import annotations

import hmac
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from advay.artifacts.store import compute_sha256
from advay.core import ArtifactIntegrityError
from advay.ml.schemas import (
    CandidateScore,
    ConversationalModelManifest,
    MLPredictionEnvelope,
)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp = np.exp(shifted)
    return np.asarray(exp / np.sum(exp), dtype=np.float64)


def _load_best_conversational_model(
    task_dir: Path,
    expected_root: Path,
) -> tuple[Any, ConversationalModelManifest, str] | None:
    if not task_dir.is_dir():
        return None
    candidates: list[tuple[bool, float, Path]] = []
    for run_dir in sorted(task_dir.iterdir()):
        manifest_p = run_dir / "manifest.json"
        model_p = run_dir / "model.joblib"
        checksums_p = run_dir / "checksums.json"
        if not (
            run_dir.is_dir()
            and manifest_p.is_file()
            and model_p.is_file()
            and checksums_p.is_file()
        ):
            continue
        manifest = ConversationalModelManifest.model_validate_json(
            manifest_p.read_text(encoding="utf-8")
        )
        non_dummy = not manifest.model_name.startswith("dummy_")
        candidates.append((non_dummy, manifest.val_selection_score, run_dir))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2].name), reverse=True)
    best_dir = candidates[0][2].resolve()
    if not best_dir.is_relative_to(expected_root.resolve()):
        raise ArtifactIntegrityError(f"Artifact path '{best_dir}' outside expected root.")

    checksums = json.loads((best_dir / "checksums.json").read_text(encoding="utf-8"))
    expected_sha = checksums.get("model.joblib")
    actual_sha = compute_sha256(best_dir / "model.joblib")
    if not expected_sha or not hmac.compare_digest(actual_sha, expected_sha):
        raise ArtifactIntegrityError(f"SHA-256 verification failed for '{best_dir}'.")

    manifest = ConversationalModelManifest.model_validate_json(
        (best_dir / "manifest.json").read_text(encoding="utf-8")
    )
    model = joblib.load(best_dir / "model.joblib")
    return model, manifest, actual_sha


def _top_k_candidates(
    model: Any,
    x_input: Any,
    top_k: int,
) -> list[CandidateScore]:
    classes = [str(c) for c in getattr(model, "classes_", [])]
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(x_input)[0], dtype=np.float64)
        order = np.argsort(probs)[::-1][:top_k]
        return [
            CandidateScore(
                label=classes[i],
                score=round(float(probs[i]), 4),
                score_type="predict_proba_uncalibrated",
            )
            for i in order
        ]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(x_input)[0], dtype=np.float64)
        approx = _softmax(raw)
        order = np.argsort(approx)[::-1][:top_k]
        return [
            CandidateScore(
                label=classes[i],
                score=round(float(approx[i]), 4),
                score_type="decision_function_softmax_approx",
            )
            for i in order
        ]
    pred = str(model.predict(x_input)[0])
    return [CandidateScore(label=pred, score=1.0, score_type="predict_proba_uncalibrated")]


class ConversationalMLRegistry:
    """In-memory registry holding verified symptom and text classifiers."""

    def __init__(self, artifact_root: Path = Path("artifacts_store")) -> None:
        self.artifact_root = artifact_root
        self.symptom_bundle = _load_best_conversational_model(
            artifact_root / "symptom_classifier", artifact_root
        )
        self.text_bundle = _load_best_conversational_model(
            artifact_root / "text_classifier", artifact_root
        )

    def predict_symptoms(
        self,
        binary_vector: dict[str, int],
        top_k: int = 5,
    ) -> MLPredictionEnvelope | None:
        """Run the verified structured symptom classifier with OOD flagging."""
        if self.symptom_bundle is None:
            return None
        model, manifest, sha = self.symptom_bundle
        row = np.asarray(
            [[1 if int(binary_vector.get(c, 0)) > 0 else 0 for c in manifest.feature_names]],
            dtype=np.uint8,
        )
        active_count = int(row.sum())
        ood_flags: list[str] = []
        if active_count == 0:
            ood_flags.append("no_active_present_symptoms")
        elif active_count == 1:
            ood_flags.append("single_symptom_low_specificity")

        scores = [] if active_count == 0 else _top_k_candidates(model, row, top_k=top_k)
        return MLPredictionEnvelope(
            model_id=manifest.run_id,
            model_name=manifest.model_name,
            model_version=manifest.model_version,
            task="symptom_classifier",
            input_schema_version=manifest.input_schema_version,
            candidate_scores=scores,
            is_calibrated=manifest.is_calibrated,
            ood_flags=ood_flags,
            evaluation_status=manifest.evaluation_status,
            limitations=manifest.limitations,
            artifact_sha256=sha,
        )

    def predict_text(self, text: str, top_k: int = 5) -> MLPredictionEnvelope | None:
        """Run the verified TF-IDF text classifier with short-input OOD flagging."""
        if self.text_bundle is None:
            return None
        model, manifest, sha = self.text_bundle
        cleaned = text.strip()
        ood_flags: list[str] = []
        if len(cleaned.split()) < 3:
            ood_flags.append("short_text_low_information")

        scores = [] if not cleaned else _top_k_candidates(model, [cleaned], top_k=top_k)
        return MLPredictionEnvelope(
            model_id=manifest.run_id,
            model_name=manifest.model_name,
            model_version=manifest.model_version,
            task="text_classifier",
            input_schema_version=manifest.input_schema_version,
            candidate_scores=scores,
            is_calibrated=manifest.is_calibrated,
            ood_flags=ood_flags,
            evaluation_status=manifest.evaluation_status,
            limitations=manifest.limitations,
            artifact_sha256=sha,
        )

    def metadata(self) -> dict[str, Any]:
        """Return safe non-sensitive model registry metadata."""
        out: dict[str, Any] = {}
        for key, bundle in (
            ("symptom_classifier", self.symptom_bundle),
            ("text_classifier", self.text_bundle),
        ):
            if bundle is None:
                continue
            _, manifest, sha = bundle
            out[key] = {
                "run_id": manifest.run_id,
                "model_name": manifest.model_name,
                "dataset_id": manifest.dataset_id,
                "n_classes": len(manifest.class_labels),
                "val_selection_metric": manifest.val_selection_metric,
                "val_selection_score": manifest.val_selection_score,
                "is_calibrated": manifest.is_calibrated,
                "evaluation_status": manifest.evaluation_status,
                "artifact_sha256": sha,
            }
        return out
