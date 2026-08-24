# EUR/USD Volatility Forecasting with Deep Learning

Portfolio project: forecasting short-horizon realized volatility on the
EUR/USD currency pair using sequence deep learning models (GRU/LSTM),
benchmarked against classical/naive baselines.

## Project goal

Predict **forward realized volatility** (rolling std of log returns,
annualized) over the next N trading days, using only information
available up to the current day. Realized volatility is the standard
target in this literature — it captures the well-documented clustering
and memory in FX volatility, which sequence models are well-suited to
learn, and it's directly comparable to classical GARCH-style forecasts.

## Structure

```
fx-volatility-forecasting/
├── data/                        # raw + processed datasets (gitignored if pushed to GitHub)
├── notebooks/
│   ├── 01_eda_volatility.ipynb  # price/return plots, vol clustering, stationarity
│   └── 02_modeling.ipynb        # baselines + GRU + LSTM + comparison + plots
├── src/
│   ├── data_prep.py             # data pull + feature/target engineering
│   ├── baselines.py             # Naive and HAR-RV (Corsi 2009) baseline models
│   ├── sequence_data.py         # time-ordered split + sequence windowing for RNNs
│   ├── models.py                # GRU and LSTM PyTorch model definitions
│   ├── train.py                 # training loop with early stopping
│   └── evaluate.py              # MSE/MAE/RMSE/QLIKE metrics + model comparison
├── models/                      # saved model weights/checkpoints
├── reports/                     # figures, writeups, final report
├── requirements.txt
└── README.md
```

## Pipeline (planned)

1. **Data**: Daily EUR/USD OHLC from Yahoo Finance (`EURUSD=X`), 2005–present.
2. **Target**: Realized volatility over the next 5 trading days (rolling
   std of log returns, annualized by √252), shifted forward.
3. **Features**: trailing realized vol, lagged returns, rolling
   skew/kurtosis, calendar features — reshaped into sequence windows
   for the GRU/LSTM input.
4. **Baselines**: naive (yesterday's trailing RV = tomorrow's forecast),
   HAR-RV (Heterogeneous Autoregressive Realized Volatility model).
5. **Deep learning models**: GRU first (fewer params, trains fast),
   then LSTM for comparison; optionally a small Transformer/attention
   variant if time allows.
6. **Evaluation**: MSE, MAE, and QLIKE loss (the standard asymmetric
   loss function in the volatility forecasting literature) on a held-out
   time-based test split. Predicted-vs-actual volatility plots over time.

## Status

- [x] Project scaffolded
- [x] Data pull + target engineering script (`src/data_prep.py`)
- [x] EDA notebook (`notebooks/01_eda_volatility.ipynb`)
- [x] Baseline models: Naive + HAR-RV (`src/baselines.py`)
- [x] Sequence windowing + time-ordered train/val/test split (`src/sequence_data.py`)
- [x] GRU model (`src/models.py`)
- [x] LSTM model (`src/models.py`)
- [x] Training loop with early stopping (`src/train.py`)
- [x] Evaluation metrics incl. QLIKE + comparison table (`src/evaluate.py`)
- [x] Modeling notebook tying it all together (`notebooks/02_modeling.ipynb`)
- [ ] Run the full pipeline on real EUR/USD data and fill in `reports/`
- [ ] Optional: Transformer/attention variant for comparison
- [ ] Optional: hyperparameter tuning (window size, hidden size, num layers)

**All code has been smoke-tested end-to-end on synthetic data of the same
shape — every module imports and runs correctly.** The only missing piece
is real data, since `yfinance` cannot reach the internet from this sandbox.

## How to run

```bash
pip install -r requirements.txt

# 1. Pull data + build features/target
python src/data_prep.py

# 2. Open notebooks in order
jupyter notebook notebooks/01_eda_volatility.ipynb
jupyter notebook notebooks/02_modeling.ipynb
```

## Evaluation metrics

- **MSE / MAE / RMSE** — standard regression error metrics.
- **QLIKE** — the loss function standard in the volatility forecasting
  literature (Patton, 2011). Unlike MSE, it's robust to noise in the
  realized-volatility proxy itself and penalizes *under*-predicting
  volatility more heavily than over-predicting it, which matches how
  volatility forecast errors actually matter in a risk-management
  context. Lower QLIKE = better.


