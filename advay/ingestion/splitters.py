"""Leakage-safe dataset splitting by patient_id or chronological index_timestamp."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from advay.core import LeakageError, SplitStrategy


@dataclass(frozen=True)
class DatasetSplits:
    """Container for train, validation, and test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    dropped_count: int = 0
    drop_reason: str = ""

    def assert_no_patient_overlap(self) -> None:
        """Verify zero patient_id overlap across train, val, and test."""
        tr_p = set(self.train["patient_id"])
        va_p = set(self.val["patient_id"])
        te_p = set(self.test["patient_id"])
        if (tr_p & va_p) or (tr_p & te_p) or (va_p & te_p):
            raise LeakageError("Patient-level overlap detected across dataset splits.")


def split_dataset(
    df: pd.DataFrame,
    strategy: SplitStrategy = SplitStrategy.PATIENT_GROUP,
    val_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = 42,
) -> DatasetSplits:
    """Split encounters into train/val/test without patient-level leakage."""
    if strategy == SplitStrategy.PATIENT_GROUP:
        splits = _split_by_patient_group(df, val_size=val_size, test_size=test_size, seed=seed)
    elif strategy == SplitStrategy.TEMPORAL:
        splits = _split_temporal(df, val_size=val_size, test_size=test_size)
    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")

    splits.assert_no_patient_overlap()
    return splits


def _split_by_patient_group(
    df: pd.DataFrame,
    val_size: float,
    test_size: float,
    seed: int,
) -> DatasetSplits:
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["patient_id"]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    relative_val = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["patient_id"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    return DatasetSplits(train=train_df, val=val_df, test=test_df)


def _split_temporal(
    df: pd.DataFrame,
    val_size: float,
    test_size: float,
) -> DatasetSplits:
    """Split chronologically by earliest encounter while preserving patient boundaries."""
    ordered = df.copy()
    ordered["_ts"] = pd.to_datetime(ordered["index_timestamp"], utc=True)
    patient_first = ordered.groupby("patient_id")["_ts"].min().sort_values()

    n_patients = len(patient_first)
    n_test = max(1, int(round(n_patients * test_size)))
    n_val = max(1, int(round(n_patients * val_size)))
    n_train = n_patients - n_val - n_test
    if n_train < 1:
        raise ValueError("Not enough unique patients for temporal train/val/test split.")

    train_patients = set(patient_first.iloc[:n_train].index)
    val_patients = set(patient_first.iloc[n_train : n_train + n_val].index)
    test_patients = set(patient_first.iloc[n_train + n_val :].index)

    # Drop any later encounters of earlier-split patients that fall after cutoff?
    # Better: assign by patient's earliest encounter, and ensure chronological non-overlap
    # by keeping encounters strictly ordered or filtering cross-boundary repeat visits.
    train_cut = patient_first.iloc[n_train - 1]
    val_cut = patient_first.iloc[n_train + n_val - 1]

    train_df = (
        ordered[ordered["patient_id"].isin(train_patients) & (ordered["_ts"] <= train_cut)]
        .drop(columns=["_ts"])
        .reset_index(drop=True)
    )
    val_df = (
        ordered[
            ordered["patient_id"].isin(val_patients)
            & (ordered["_ts"] > train_cut)
            & (ordered["_ts"] <= val_cut)
        ]
        .drop(columns=["_ts"])
        .reset_index(drop=True)
    )
    test_df = (
        ordered[ordered["patient_id"].isin(test_patients) & (ordered["_ts"] > val_cut)]
        .drop(columns=["_ts"])
        .reset_index(drop=True)
    )

    dropped = len(ordered) - (len(train_df) + len(val_df) + len(test_df))
    reason = (
        "cross_boundary_repeat_encounters_dropped_to_preserve_temporal_and_patient_isolation"
        if dropped > 0
        else ""
    )
    return DatasetSplits(
        train=train_df,
        val=val_df,
        test=test_df,
        dropped_count=dropped,
        drop_reason=reason,
    )
