"""
Evaluation metrics for volatility forecasts.

QLIKE is included because it's the standard loss function in the
realized volatility forecasting literature unlike MSE, it's robust to the choice of volatility proxy and penalizes
under prediction of volatility more heavily than over prediction,
which matters in risk management contexts (underestimating vol is
the costlier mistake).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def qlike_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    QLIKE = mean( y_true/y_pred - log(y_true/y_pred) - 1 )

    Both y_true and y_pred should be volatility (or variance) levels,
    strictly positive. Clip to eps to avoid division by zero / log(0).
    """
    y_true = np.clip(y_true, eps, None)
    y_pred = np.clip(y_pred, eps, None)
    ratio = y_true / y_pred
    return float(np.mean(ratio - np.log(ratio) - 1))


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the standard metric set for a volatility forecast."""
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "QLIKE": qlike_loss(y_true, y_pred),
    }


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """
    results: {"model_name": {"MSE": ..., "MAE": ..., ...}, ...}
    Returns a tidy comparison DataFrame, sorted by QLIKE (ascending = better).
    """
    df = pd.DataFrame(results).T
    if "QLIKE" in df.columns:
        df = df.sort_values("QLIKE")
    return df
