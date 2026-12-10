# m8-signal-model

A trade filter for a crypto trend-following bot (EMA 9/21 crossover on 1-hour candles, 4-hour EMA 50/200 trend,
RSI and ADX filters, ATR stops). For each signal the model estimates the chance that price reaches **+1R** (one
stop-distance in profit, where the bot banks half and moves its stop to breakeven) **before the stop**. The bot can
then skip signals that score low.

> Research code, not financial advice. The edge found is small and needs live, log-only confirmation before use.

## Data
Free public Binance USDT-perpetual data from [data.binance.vision](https://data.binance.vision) (no API key),
January 2020 to November 2026, **all 655 perpetuals including 136 delisted ones** (no survivorship bias):
1-hour candles, 5-minute candles (~10 GB) and funding-rate history. Trades whose fees would exceed 0.3R are left
out, as the bot skips them too.

## How it works
| Step | File | What it does |
|---|---|---|
| 1 | `src/download.py` | Downloads monthly 1h / 5m / funding files (128 in parallel, resumable), one parquet per coin |
| 2 | `src/dataset.py` | Every EMA 9/21 cross on every coin (630k rows; the bot's own signals are `rule_ok = 1`), 28 features from closed candles only (incl. funding, listing age), the last 64 1h and 144 5m candles for the networks, and the bot's exits replayed for the label and the result in R (fees included) |
| 3 | `src/train.py` | Walk-forward: for each test year 2023-2026, train on earlier data, choose settings and the score cut-off on the 6 months before it, report on the year. LightGBM (CPU), XGBoost (GPU) and a sweep of 10 transformer sizes x 3 seeds (GPU) |
| 4 | `src/dense.py` | Research: a transformer on **every** 1h candle of every coin (13.6M rows, long and short labels), judged on the same cross trades |
| 5 | `src/tune.py` | Random search over XGBoost (GPU) and LightGBM (CPU) settings, chosen on validation years only |
| – | `src/predict.py`, `src/serve.py` | Score a live signal with the tree models (CPU only); optional HTTP API |

`pipeline.sh` runs steps 1-3 unattended; `dense_pipeline.sh` and `gpu_queue.sh` queue steps 4-5. Trained on one
NVIDIA H200 (141 GB): download ~30 min, dataset ~10 min, sweep ~6 h, dense ~1 h per year.

## Results (test years never used for training or choosing)
R = the trade's result in stop-distances, after fees. "Bot signals" = the trades the bot's own rules take.

| Model | Test AUC (avg) | Bot signals: no filter -> with filter (avg of 4 years) |
|---|---|---|
| **trees (LightGBM + XGBoost)**, served | **0.5305** | -0.021R -> **+0.033R** |
| LightGBM | 0.5302 | -0.021R -> +0.049R |
| trees + transformer ensemble | 0.5284 | -0.021R -> +0.045R |
| best transformer | 0.5242 | -0.021R -> +0.025R |
| trees with tuned settings (~800 trials) | 0.5294 | -0.021R -> +0.034R (no better; 2026 worse) |
| dense transformer (13.6M rows; also a 3x larger one) | 0.51 | weaker than the trees |

Per year, the served trees model:

| Year | Bot signals, no filter | Kept by the filter |
|---|---|---|
| 2023 | 6,189 trades, -0.064R | 2,377 trades, **-0.119R** (worse) |
| 2024 | 8,918 trades, +0.024R | 3,940 trades, **+0.106R** |
| 2025 | 15,257 trades, -0.011R | 3,206 trades, **+0.100R** |
| 2026 (to Nov) | 16,839 trades, -0.030R | 3,077 trades, **+0.044R** |

**What this means:** an AUC around 0.53 is a weak signal, but in the three most recent years the filter turned the
bot's slightly losing signals into slightly winning ones on thousands of unseen trades. It did not help in 2023.
Bigger networks did not beat the trees. Full numbers: `models/metrics.json` (per model, per year) and
`models/runs.jsonl` (every run), `models/tuned/` (the settings search); `models/nn.pt` is the best transformer (research only).

## Run it
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt numba xgboost
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU server only
DATA_ROOT=/big/disk/data ./pipeline.sh            # SWEEP=quick or NN=0 for a short run
```
