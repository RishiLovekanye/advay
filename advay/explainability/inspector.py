"""Explainability and feature-provenance attribution for ADVAY pipelines."""

from typing import Any

import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from advay.core import FeatureSpec
from advay.preprocessing import extract_feature_frame


class FeatureImportanceEntry(BaseModel):
    """Permutation importance summary mapped back to documented feature provenance."""

    feature_name: str
    provenance: str
    importance_mean: float
    importance_std: float


def compute_permutation_importance(
    pipeline: Pipeline,
    eval_df: pd.DataFrame,
    y_eval: NDArray[Any],
    feature_specs: list[FeatureSpec],
    scoring: str,
    seed: int = 42,
    n_repeats: int = 5,
) -> list[FeatureImportanceEntry]:
    """Compute permutation importance on raw input features and map to provenance."""
    x_eval = extract_feature_frame(eval_df, feature_specs)
    result = permutation_importance(
        pipeline,
        x_eval,
        y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    entries = [
        FeatureImportanceEntry(
            feature_name=spec.name,
            provenance=spec.provenance,
            importance_mean=round(float(mean), 6),
            importance_std=round(float(std), 6),
        )
        for spec, mean, std in zip(
            feature_specs, result.importances_mean, result.importances_std, strict=True
        )
    ]
    return sorted(entries, key=lambda e: abs(e.importance_mean), reverse=True)
