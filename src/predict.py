"""Score a live signal with the trained tree models (LightGBM + XGBoost averaged; CPU only, no GPU needed).

    import predict
    p = predict.score(klines, btc_klines, funding, listed_ms)   # chance (0-1) of reaching +1R before the stop

klines / btc_klines: raw Binance Futures 1h klines (fapiPublicGetKlines, limit=1500), closed candles only.
At least ~900 candles are needed (the 4h trend uses a 200-candle EMA).
funding: [(time ms, rate), ...] recent funding payments (fapi/v1/fundingRate), or None.
listed_ms: when the coin was listed (exchangeInfo onboardDate), or None.
median_atr_pct: the median ATR/price of the coins scanned right now, or None to treat the coin as typical.
Returns None when the last candle is not an EMA 9/21 cross."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from features import COIN_FEATURES, enrich

from config import MODELS
_M = {}


def load():
    if not _M:
        cfg = json.loads((MODELS / "serve.json").read_text())
        b = xgb.Booster()
        b.load_model(str(MODELS / "xgboost.json"))
        _M.update(cfg=cfg, lgb=lgb.Booster(model_file=str(MODELS / "lightgbm.txt")), xgb=b)
    return _M


def frame(k):
    df = pd.DataFrame([list(x[:6]) + [x[9]] for x in k], columns=["ts", "open", "high", "low", "close", "volume",
                                                                   "taker_buy_volume"])
    return df.astype(float).astype({"ts": "int64"})


def score(klines, btc_klines, funding=None, listed_ms=None, median_atr_pct=None):
    m = load()
    f = pd.DataFrame(funding or [], columns=["ts", "rate"]).astype({"ts": "int64", "rate": float}) if funding else None
    c, b = enrich(frame(klines), f, listed_ms), enrich(frame(btc_klines))
    row = c.iloc[-1]
    d = int(row.cross)
    if d == 0:
        return None
    x = row[COIN_FEATURES].to_dict()
    x["btc_ret_24"] = float(np.log(b.close).diff(24).iloc[-1]) * d
    x["btc_trend"] = float(b.trend.iloc[-1]) * d
    x["vol_rel"] = row.atr_pct / median_atr_pct if median_atr_pct else 1.0
    x["has_5m"] = 1
    X = pd.DataFrame([x])[m["cfg"]["features"]].astype(float)
    p_lgb = m["lgb"].predict(X.to_numpy())[0]
    p_xgb = m["xgb"].predict(xgb.DMatrix(X.to_numpy()))[0]
    return float((p_lgb + p_xgb) / 2)


def threshold():
    return float(load()["cfg"]["threshold"])
