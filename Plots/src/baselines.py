"""
HAR-RV (Heterogeneous Autoregressive Realized Volatility) baseline.

The HAR-RV model regresses future realized volatility on
realized volatility averaged over three horizons: daily, weekly, monthly.
It's the standard econometric baseline in the volatility forecasting
literature any ML/DL model should be compared against this, not just
a naive random-walk forecast.

    RV_{t+h} = b0 + b_d * RV_d(t) + b_w * RV_w(t) + b_m * RV_m(t) + e_t

where:
    RV_d(t) = realized vol on day t (or trailing `daily` window)
    RV_w(t) = average realized vol over the trailing `weekly` window
    RV_m(t) = average realized vol over the trailing `monthly` window
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def build_har_features(
    rv_series: pd.Series,
    daily: int = 1,
    weekly: int = 5,
    monthly: int = 22,
) -> pd.DataFrame:
    """
    Construct HAR-RV features from a trailing realized volatility series.

    rv_series: a daily realized volatility series
    returns: DataFrame with columns rv_d, rv_w, rv_m
    (the three averaging windows are the standard values used in the literature)
    """
    feats = pd.DataFrame(index=rv_series.index)
    feats["rv_d"] = rv_series.rolling(daily).mean()
    feats["rv_w"] = rv_series.rolling(weekly).mean()
    feats["rv_m"] = rv_series.rolling(monthly).mean()
    return feats


class HARRVModel:
    """Thin wrapper around sklearn LinearRegression for the HAR-RV baseline."""

    def __init__(self, daily: int = 1, weekly: int = 5, monthly: int = 22):
        self.daily = daily
        self.weekly = weekly
        self.monthly = monthly
        self.model = LinearRegression()

    def _features(self, rv_series: pd.Series) -> pd.DataFrame:
        return build_har_features(rv_series, self.daily, self.weekly, self.monthly)

    def fit(self, rv_series: pd.Series, target: pd.Series):
        X = self._features(rv_series)
        aligned = X.join(target.rename("target")).dropna()
        self.model.fit(aligned[["rv_d", "rv_w", "rv_m"]], aligned["target"])
        return self

    def predict(self, rv_series: pd.Series) -> pd.Series:
        X = self._features(rv_series).dropna()
        preds = self.model.predict(X)
        return pd.Series(preds, index=X.index, name="har_rv_pred")


class NaiveRVModel:
    """Naive baseline: tomorrow's forecast = today's trailing realized vol."""

    def fit(self, *args, **kwargs):
        return self 

    def predict(self, rv_series: pd.Series) -> pd.Series:
        return rv_series.rename("naive_pred")
