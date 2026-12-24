"""Model registry and estimator factories for ADVAY Acuity and Deterioration."""

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from advay.core import TaskType

ACUITY_MODELS: tuple[str, ...] = ("dummy_most_frequent", "logistic_regression", "random_forest")
DETERIORATION_MODELS: tuple[str, ...] = (
    "dummy_stratified",
    "logistic_regression",
    "hist_gradient_boosting",
)


def create_estimator(
    task: TaskType,
    model_name: str,
    seed: int = 42,
    calibrate: bool = False,
) -> BaseEstimator:
    """Instantiate a typed scikit-learn estimator for the given task."""
    if task == TaskType.ACUITY:
        base = _create_acuity_estimator(model_name, seed)
    elif task == TaskType.DETERIORATION:
        base = _create_deterioration_estimator(model_name, seed)
    else:
        raise ValueError(f"Unsupported task: {task}")

    if calibrate and not model_name.startswith("dummy_"):
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    return base


def _create_acuity_estimator(model_name: str, seed: int) -> BaseEstimator:
    if model_name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    raise ValueError(f"Unknown acuity model '{model_name}'. Available: {ACUITY_MODELS}")


def _create_deterioration_estimator(model_name: str, seed: int) -> BaseEstimator:
    if model_name == "dummy_stratified":
        return DummyClassifier(strategy="stratified", random_state=seed)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(
        f"Unknown deterioration model '{model_name}'. Available: {DETERIORATION_MODELS}"
    )
