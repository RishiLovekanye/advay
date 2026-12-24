"""Missingness-preserving preprocessing pipelines for ADVAY."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from advay.core import FeatureDtype, FeatureSpec


def _clean_physical_bounds(
    x: pd.DataFrame | NDArray[np.float64],
    bounds: list[tuple[float, float] | None],
) -> NDArray[np.float64]:
    """Convert numeric values outside declared physical_bounds to NaN."""
    arr = np.asarray(x, dtype=np.float64).copy()
    for col_idx, col_bounds in enumerate(bounds):
        if col_bounds is None:
            continue
        low, high = col_bounds
        col = arr[:, col_idx]
        invalid = (~np.isnan(col)) & ((col < low) | (col > high))
        col[invalid] = np.nan
    return arr


def _booleans_to_float(x: pd.DataFrame | NDArray[np.object_]) -> NDArray[np.float64]:
    """Convert boolean/nullable-boolean arrays to float64 preserving NaNs."""
    arr = np.asarray(x, dtype=object)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    for idx in np.ndindex(arr.shape):
        val = arr[idx]
        if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
            out[idx] = np.nan
        else:
            out[idx] = 1.0 if bool(val) else 0.0
    return out


def extract_feature_frame(df: pd.DataFrame, feature_specs: list[FeatureSpec]) -> pd.DataFrame:
    """Return a copy containing only the declared feature columns in deterministic order."""
    cols = [spec.name for spec in feature_specs]
    return df[cols].copy()


def compute_missingness_profile(df: pd.DataFrame, feature_names: list[str]) -> dict[str, float]:
    """Compute per-feature missingness fraction in [0.0, 1.0]."""
    if df.empty:
        return {name: 0.0 for name in feature_names}
    return {name: round(float(df[name].isna().mean()), 6) for name in feature_names}


def build_preprocessor(feature_specs: list[FeatureSpec]) -> ColumnTransformer:
    """Build a train-only-fit ColumnTransformer that preserves missingness signals.

    Missing values are never replaced with normal clinical defaults; instead,
    explicit missingness indicators are emitted alongside statistical imputation
    fit exclusively on the training split.
    """
    numeric_cols = [f.name for f in feature_specs if f.dtype == FeatureDtype.NUMERIC]
    categorical_cols = [f.name for f in feature_specs if f.dtype == FeatureDtype.CATEGORICAL]
    boolean_cols = [f.name for f in feature_specs if f.dtype == FeatureDtype.BOOLEAN]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_cols:
        numeric_specs = [f for f in feature_specs if f.dtype == FeatureDtype.NUMERIC]
        bounds_list = [f.physical_bounds for f in numeric_specs]
        num_pipe = Pipeline(
            steps=[
                (
                    "bounds_cleaner",
                    FunctionTransformer(
                        _clean_physical_bounds,
                        kw_args={"bounds": bounds_list},
                        feature_names_out="one-to-one",
                    ),
                ),
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant", fill_value="__MISSING__", add_indicator=True
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", cat_pipe, categorical_cols))

    if boolean_cols:
        bool_pipe = Pipeline(
            steps=[
                (
                    "to_float",
                    FunctionTransformer(_booleans_to_float, feature_names_out="one-to-one"),
                ),
                ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
            ]
        )
        transformers.append(("boolean", bool_pipe, boolean_cols))

    return ColumnTransformer(
        transformers=transformers, remainder="drop", verbose_feature_names_out=True
    )
