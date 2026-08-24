"""
Sequence windowing and time-ordered splitting for the GRU/LSTM models.

Time series rule: NEVER shuffle before splitting. Splits are made
chronologically (train = earliest, val = middle, test = most recent)
to avoid lookahead leakage. Scaling (StandardScaler) is fit ONLY on
the training set and applied to val/test — fitting on the full
dataset would leak future information into the training process.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "log_return",
    "rv_trailing",
    "ret_lag1",
    "ret_lag2",
    "ret_lag5",
    "rolling_skew",
    "rolling_kurt",
]
TARGET_COL = "target_rv"


@dataclass
class SequenceData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    dates_train: pd.DatetimeIndex
    dates_val: pd.DatetimeIndex
    dates_test: pd.DatetimeIndex
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


def time_ordered_split(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time indexed DataFrame chronologically into train/val/test."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def make_sequences(
    features: np.ndarray,
    target: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert flat (n_samples, n_features) arrays into overlapping sequences
    of length `window` for RNN input: X shape to  (n_sequences, window, n_features).
    """
    X, y = [], []
    for i in range(window, len(features)):
        X.append(features[i - window:i])
        y.append(target[i])
    return np.array(X), np.array(y)


def prepare_sequence_data(
    df: pd.DataFrame,
    window: int = 20,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    feature_cols: list[str] = FEATURE_COLS,
    target_col: str = TARGET_COL,
) -> SequenceData:
    """
    Full pipeline: time-ordered split -> scale (fit on train only) ->
    build overlapping sequence windows for each split.
    """
    train_df, val_df, test_df = time_ordered_split(df, train_frac, val_frac)

    feature_scaler = StandardScaler().fit(train_df[feature_cols])
    target_scaler = StandardScaler().fit(train_df[[target_col]])

    def _scale(split_df):
        X = feature_scaler.transform(split_df[feature_cols])
        y = target_scaler.transform(split_df[[target_col]]).ravel()
        return X, y

    X_train_flat, y_train_flat = _scale(train_df)
    X_val_flat, y_val_flat = _scale(val_df)
    X_test_flat, y_test_flat = _scale(test_df)

    X_train, y_train = make_sequences(X_train_flat, y_train_flat, window)
    X_val, y_val = make_sequences(X_val_flat, y_val_flat, window)
    X_test, y_test = make_sequences(X_test_flat, y_test_flat, window)

    return SequenceData(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        dates_train=train_df.index[window:],
        dates_val=val_df.index[window:],
        dates_test=test_df.index[window:],
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )
