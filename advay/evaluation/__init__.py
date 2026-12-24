"""Evaluation reports and model cards for ADVAY."""

from advay.evaluation.reports import (
    EXPERIMENTAL_DISCLAIMER,
    AcuityEvaluationReport,
    DeteriorationEvaluationReport,
    evaluate_acuity_model,
    evaluate_deterioration_model,
    generate_model_card_markdown,
    save_evaluation_bundle,
)

__all__ = [
    "AcuityEvaluationReport",
    "DeteriorationEvaluationReport",
    "EXPERIMENTAL_DISCLAIMER",
    "evaluate_acuity_model",
    "evaluate_deterioration_model",
    "generate_model_card_markdown",
    "save_evaluation_bundle",
]
