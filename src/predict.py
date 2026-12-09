"""Score a live signal with the trained LightGBM model (CPU only, no GPU or torch needed).

    import predict
    p = predict.score(klines, btc_klines)      # chance (0-1) the trade reaches +1R before its stop

klines / btc_klines: raw Binance Futures 1h klines (fapiPublicGetKlines, limit=1500), closed candles only,
for the coin and for BTCUSDT. At least ~900 candles are needed (the 4h trend uses a 200-candle EMA).
median_atr_pct: the median ATR/price of the coins scanned right now (the bot's volatility sizing already has it);
leave it out to treat the coin as typical. Returns None when the last candle is not an EMA 9/21 cross."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, enrich

_MODEL = Path(__file__).resolve().parent.parent / "models" / "lightgbm.txt"
_BOOSTER = []


def _frame(k):
    df = pd.DataFrame([x[:6] + [x[9]] for x in k], columns=["ts", "open", "high", "low", "close", "volume",
                                                            "taker_buy_volume"])
    return df.astype(float).astype({"ts": "int64"})


def score(klines, btc_klines, median_atr_pct=None):
    if not _BOOSTER:
        _BOOSTER.append(lgb.Booster(model_file=str(_MODEL)))
    m, b = enrich(_frame(klines)), enrich(_frame(btc_klines))
    row = m.iloc[-1]
    d = int(row.cross)
    if d == 0:
        return None
    x = row[FEATURES[:-3]].to_dict()
    x["btc_ret_24"] = float(np.log(b.close).diff(24).iloc[-1]) * d
    x["btc_trend"] = float(b.trend.iloc[-1]) * d
    x["vol_rel"] = row.atr_pct / median_atr_pct if median_atr_pct else 1.0
    return float(_BOOSTER[0].predict(pd.DataFrame([x])[FEATURES])[0])
