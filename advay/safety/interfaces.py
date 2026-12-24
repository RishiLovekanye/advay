"""Safety boundaries, human-oversight contracts, and testable placeholder hooks.

This module contains software interfaces and testable placeholder data-quality
checks. It does NOT encode clinical thresholds or operational medical decisions.
"""

from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, Field

from advay.core import FeatureSpec, TaskType
from advay.evaluation import EXPERIMENTAL_DISCLAIMER


class SafetyCheckResult(BaseModel):
    """Result of evaluating a software safety or data-quality policy hook."""

    passed: bool
    flags: list[str] = Field(default_factory=list)
    requires_human_review: bool = True


class SafetyPolicyHook(Protocol):
    """Software interface for pluggable pre/post-prediction safety checks."""

    def evaluate(
        self,
        features: dict[str, Any],
        feature_specs: list[FeatureSpec],
    ) -> SafetyCheckResult: ...


class InputQualityPolicyHook:
    """Testable placeholder hook for input completeness and physical-bounds checks.

    Uses configurable software data-quality limits, not clinical thresholds.
    """

    def __init__(self, max_missing_fraction: float = 0.5) -> None:
        if not 0.0 <= max_missing_fraction <= 1.0:
            raise ValueError("max_missing_fraction must be in [0.0, 1.0].")
        self.max_missing_fraction = max_missing_fraction

    def evaluate(
        self,
        features: dict[str, Any],
        feature_specs: list[FeatureSpec],
    ) -> SafetyCheckResult:
        flags: list[str] = []
        if not feature_specs:
            return SafetyCheckResult(
                passed=False, flags=["no_features_declared"], requires_human_review=True
            )

        missing_count = 0
        for spec in feature_specs:
            val = features.get(spec.name)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                missing_count += 1
                continue
            if spec.physical_bounds is not None and isinstance(val, (int, float)):
                low, high = spec.physical_bounds
                if not (low <= float(val) <= high):
                    flags.append(f"out_of_physical_bounds:{spec.name}")

        missing_frac = missing_count / len(feature_specs)
        if missing_frac > self.max_missing_fraction:
            flags.append(f"high_missingness:{missing_frac:.2f}")

        return SafetyCheckResult(
            passed=len(flags) == 0,
            flags=flags,
            requires_human_review=True,
        )


class ExperimentalPredictionEnvelope(BaseModel):
    """Mandatory output contract enforcing experimental research boundaries."""

    task: TaskType
    is_experimental_research_output: Literal[True] = True
    requires_human_oversight: Literal[True] = True
    disclaimer: str = EXPERIMENTAL_DISCLAIMER
    model_name: str
    run_id: str
    artifact_sha256: str
    prediction: int | float
    probabilities: dict[str, float]
    input_quality_flags: list[str] = Field(default_factory=list)


def wrap_experimental_prediction(
    task: TaskType,
    model_name: str,
    run_id: str,
    artifact_sha256: str,
    prediction: int | float,
    probabilities: dict[str, float],
    safety_result: SafetyCheckResult | None = None,
) -> ExperimentalPredictionEnvelope:
    """Wrap raw model output into an explicit non-clinical research envelope."""
    flags = list(safety_result.flags) if safety_result is not None else []
    return ExperimentalPredictionEnvelope(
        task=task,
        model_name=model_name,
        run_id=run_id,
        artifact_sha256=artifact_sha256,
        prediction=prediction,
        probabilities=probabilities,
        input_quality_flags=flags,
    )
