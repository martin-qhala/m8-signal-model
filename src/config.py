"""Settings shared by every step. Paths can be moved with DATA_ROOT (default ./data)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_ROOT", ROOT / "data"))
RAW = DATA / "raw"            # monthly CSVs from data.binance.vision
CANDLES = DATA / "candles"    # one parquet per coin (1h)
DATASET = DATA / "dataset.parquet"
MODELS = ROOT / "models"

# Liquid USDT perpetuals on Binance Futures. A coin listed later simply has fewer rows.
SYMBOLS = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC", "BCH", "TRX", "ATOM",
           "ETC", "FIL", "NEAR", "UNI", "AAVE", "XLM", "ALGO", "SAND", "APT", "ARB", "OP", "SUI", "INJ", "TIA",
           "SEI", "WLD"]
START = "2020-01"

# Time splits (UTC). Train on the past, pick the threshold on VALID, report on TEST (never seen in training).
TRAIN_END = "2024-07-01"
VALID_END = "2025-01-01"

# Labels: same exits as the bot's strategy.py
ATR_STOP_MULT = 1.5
HORIZON = 72          # hours a trade may stay open in the simulation
FEE_PCT = 0.0008      # round trip taker fees
SEQ_LEN = 64          # candles the neural network looks back over
