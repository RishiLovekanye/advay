"""Verified artifact auto-loader for the ADVAY FastAPI interface."""

import json
from pathlib import Path
from typing import Any

from advay.api.app import LoadedModelBundle
from advay.artifacts import load_model_artifact
from advay.core import (
    CollectionPhase,
    FeatureDtype,
    FeatureSpec,
    RunManifest,
    TaskType,
)
from advay.ingestion import (
    CANONICAL_TRIAGE_SCHEMA,
    EICU_FEATURE_SCHEMA,
    MIETIC_FEATURE_SCHEMA,
    MIMIC_ED_FEATURE_SCHEMA,
    SYNTHEA_DETERIORATION_SCHEMA,
    default_feature_schema,
)


def _known_feature_spec_map() -> dict[str, FeatureSpec]:
    specs: dict[str, FeatureSpec] = {}
    for schema in (
        default_feature_schema(),
        SYNTHEA_DETERIORATION_SCHEMA,
        MIMIC_ED_FEATURE_SCHEMA,
        MIETIC_FEATURE_SCHEMA,
        EICU_FEATURE_SCHEMA,
        CANONICAL_TRIAGE_SCHEMA,
    ):
        for spec in schema.features:
            specs.setdefault(spec.name, spec)
    return specs


def resolve_feature_specs(manifest: RunManifest) -> list[FeatureSpec]:
    """Resolve FeatureSpec metadata for all features declared in a RunManifest."""
    known = _known_feature_spec_map()
    resolved: list[FeatureSpec] = []
    for name in manifest.feature_names:
        if name in known:
            resolved.append(known[name])
        else:
            resolved.append(
                FeatureSpec(
                    name=name,
                    dtype=FeatureDtype.NUMERIC,
                    collection_phase=CollectionPhase.TRIAGE_INITIAL,
                    provenance=f"{manifest.dataset_card.dataset_id}.{name}",
                )
            )
    return resolved


def load_best_bundle_for_task(
    artifact_root: Path,
    task: TaskType,
    signing_key: bytes | None = None,
    require_signature: bool = False,
) -> LoadedModelBundle | None:
    """Load the highest validation-scoring verified artifact for a task."""
    task_dir = artifact_root / task.value
    if not task_dir.is_dir():
        return None

    candidates: list[tuple[bool, float, Path]] = []
    for run_dir in sorted(task_dir.iterdir()):
        manifest_path = run_dir / "manifest.json"
        model_path = run_dir / "model.joblib"
        if not (run_dir.is_dir() and manifest_path.is_file() and model_path.is_file()):
            continue
        manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        is_non_dummy = not manifest.model_name.startswith("dummy_")
        score = manifest.val_selection_score if manifest.val_selection_score is not None else -1.0
        candidates.append((is_non_dummy, score, run_dir))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1], item[2].name), reverse=True)
    best_dir = candidates[0][2]
    pipeline, manifest, sha256 = load_model_artifact(
        best_dir,
        expected_root=artifact_root,
        signing_key=signing_key,
        require_signature=require_signature,
    )
    eval_path = best_dir / "evaluation_report.json"
    eval_summary: dict[str, Any] | None = None
    if eval_path.is_file():
        eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))

    return LoadedModelBundle(
        pipeline=pipeline,
        manifest=manifest,
        sha256=sha256,
        feature_specs=resolve_feature_specs(manifest),
        evaluation_summary=eval_summary,
    )


def load_default_bundles(
    artifact_root: Path = Path("artifacts_store"),
    signing_key: bytes | None = None,
    require_signature: bool = False,
) -> dict[TaskType, LoadedModelBundle]:
    """Load verified ACUITY and DETERIORATION bundles from `artifact_root`."""
    bundles: dict[TaskType, LoadedModelBundle] = {}
    for task in (TaskType.ACUITY, TaskType.DETERIORATION):
        bundle = load_best_bundle_for_task(
            artifact_root,
            task,
            signing_key=signing_key,
            require_signature=require_signature,
        )
        if bundle is not None:
            bundles[task] = bundle
    return bundles
