import numpy as np
import pandas as pd
import yfinance as yf


TICKER = "EURUSD=X"
START_DATE = "2005-01-01"
END_DATE = None  
RV_WINDOW = 10          
FORECAST_HORIZON = 5    
TRADING_DAYS_PER_YEAR = 252

RAW_PATH = "data/eurusd_raw.csv"
PROCESSED_PATH = "data/eurusd_processed.csv"


def fetch_data(ticker: str = TICKER, start: str = START_DATE, end: str | None = END_DATE) -> pd.DataFrame:
    """Download daily OHLC data from Yahoo Finance."""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker}. Check ticker symbol or network access.")
    df = df.rename(columns=str.lower)
    df.index.name = "date"
    return df


def compute_log_returns(df: pd.DataFrame, price_col: str = "close") -> pd.Series:
  
    return np.log(df[price_col] / df[price_col].shift(1))


def compute_realized_volatility(
    log_returns: pd.Series,
    window: int = RV_WINDOW,
    annualize: bool = True,
) -> pd.Series:
    
    rv = log_returns.rolling(window=window).std()
    if annualize:
        rv = rv * np.sqrt(TRADING_DAYS_PER_YEAR)
    return rv


def build_dataset(
    ticker: str = TICKER,
    rv_window: int = RV_WINDOW,
    horizon: int = FORECAST_HORIZON,
) -> pd.DataFrame:
   
    raw = fetch_data(ticker)
    raw.to_csv(RAW_PATH)

    df = pd.DataFrame(index=raw.index)
    df["close"] = raw["close"]
    df["log_return"] = compute_log_returns(raw)

  
    df["rv_trailing"] = compute_realized_volatility(df["log_return"], window=rv_window)


    df["ret_lag1"] = df["log_return"].shift(1)
    df["ret_lag2"] = df["log_return"].shift(2)
    df["ret_lag5"] = df["log_return"].shift(5)
    df["rolling_skew"] = df["log_return"].rolling(rv_window).skew()
    df["rolling_kurt"] = df["log_return"].rolling(rv_window).kurt()
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month


    future_rv = compute_realized_volatility(df["log_return"], window=horizon)
    df["target_rv"] = future_rv.shift(-horizon)

    df = df.dropna().copy()
    df.to_csv(PROCESSED_PATH)
    return df


if __name__ == "__main__":
    dataset = build_dataset()
    print(f"Processed dataset shape: {dataset.shape}")
    print(dataset.head())
    print(f"\nSaved to: {PROCESSED_PATH}")
