"""Settings shared by every step. Data location: DATA_ROOT (default ./data)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_ROOT", ROOT / "data"))
RAW = DATA / "raw"                 # monthly CSVs from data.binance.vision
CANDLES = DATA / "candles"         # candles/<interval>/<COIN>.parquet
FUNDING = DATA / "funding"         # funding/<COIN>.parquet
DATASET = DATA / "dataset.parquet"
MODELS = Path(os.getenv("MODELS_DIR", ROOT / "models"))   # where train.py saves and the API loads

# COINS=all (default): every USDT perpetual Binance lists or listed, delisted ones included (no survivorship bias).
# COINS=core: the 30 liquid coins of the first version. Or a comma-separated list: COINS=BTC,ETH,SOL
CORE = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC", "BCH", "TRX", "ATOM",
        "ETC", "FIL", "NEAR", "UNI", "AAVE", "XLM", "ALGO", "SAND", "APT", "ARB", "OP", "SUI", "INJ", "TIA",
        "SEI", "WLD"]
COINS = os.getenv("COINS", "all").strip()
START = os.getenv("START", "2020-01")
MIN_CANDLES = 2000                 # coins with less 1h history are left out (~3 months)

# Walk-forward test years: for each, train on everything up to 6 months before it, tune on those 6 months,
# test on the year. FINAL: the model the API serves, trained on all but the last VALID_MONTHS months.
TEST_YEARS = [2023, 2024, 2025, 2026]
VALID_MONTHS = 6

# Labels: same exits as the bot's strategy.py
ATR_STOP_MULT = 1.5
HORIZON = 72          # hours a trade may stay open in the simulation
FEE_PCT = 0.0008      # round trip taker fees
MAX_FEE_R = 0.3       # skip trades whose fees exceed 0.3R (the bot skips them too: stop too tight)
SEQ_LEN = 64          # 1h candles the neural network sees
SEQ5_LEN = 144        # 5m candles the neural network sees (12 hours)
