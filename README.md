# m8-signal-model

A trade filter for a crypto trend-following bot (EMA 9/21 crossover on 1-hour candles, 4-hour EMA 50/200 trend,
RSI and ADX filters, ATR stops). For each signal the model estimates the chance that price reaches **+1R** (one
stop-distance in profit, where the bot banks half and moves its stop to breakeven) **before the stop**. The bot can
then skip signals that score low.

> Research code, not financial advice. The results below are modest and need more testing before any live use.

## Data
Free public Binance USDT-perpetual 1h candles from [data.binance.vision](https://data.binance.vision) (no API key),
January 2020 to November 2026, 30 liquid coins. The archive includes taker-buy volume, which the features use.

## How it works
| Step | File | What it does |
|---|---|---|
| 1 | `src/download.py` | Downloads monthly candle files, saves one parquet per coin |
| 2 | `src/dataset.py` | Finds every EMA 9/21 cross (the bot's own signals are `rule_ok = 1`), computes 24 features from closed candles only, and replays the bot's exits to get the label and the result in R (fees included) |
| 3 | `src/train.py` | Trains LightGBM (CPU) and a 1D-CNN neural network (GPU), picks a score cut-off on the validation months, reports on the test months |
| – | `src/predict.py` | Scores a live signal from raw Binance klines with the LightGBM model |

Time splits: train before 2024-07, validation 2024-07 to 2024-12, **test 2025-01 to 2026-11 (never used for training
or tuning)**.

## Run it
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU server only
DATA_ROOT=/path/to/big/disk/data ./run.sh            # or ./run.sh --no-nn without a GPU
```
On an NVIDIA H200: download ~2 min, dataset ~1.5 min, training ~10 s.

## Results on the test period (2025-01 to 2026-11)
R = the trade's result in stop-distances, after fees.

| | AUC | Bot signals: trades / avg R | With filter: trades / avg R |
|---|---|---|---|
| LightGBM | 0.524 | 1,795 / −0.068R | 1,190 / −0.028R |
| Neural network | 0.531 | 1,795 / −0.068R | 308 / −0.006R |

Across all 22,980 EMA crosses (not only the bot's filtered ones) the neural network kept 5,593 trades averaging
+0.035R, against −0.045R for taking them all.

**What this means:** an AUC of 0.52–0.53 is only a little better than guessing. The filter cuts the strategy's
losses but does not yet make the bot's own signals profitable. Full numbers are in `models/metrics.json`.

## Ideas to improve it
- Walk-forward retraining (retrain every few months) instead of one fixed split
- More inputs: funding rate, open interest, order-book data, longer histories
- Predict the R result directly (regression) instead of win/lose
- Test inside the bot's own backtester before trusting any of it with money
