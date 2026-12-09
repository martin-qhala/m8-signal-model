"""Scoring API for the bot. Runs on the GPU server:
    M8_API_KEY=... uvicorn serve:app --app-dir src --host 127.0.0.1 --port 8000

POST /score  {"symbol": "SOL"}   header  Authorization: Bearer <M8_API_KEY>
-> {"symbol": "SOL", "direction": 1, "p": 0.53, "threshold": 0.51, "take": true, "candle": "2026-12-09T11:00:00Z"}
direction 0 = the last closed 1h candle is not an EMA 9/21 cross, so there is nothing to score.
GET /health -> model loaded, threshold, test results. No key needed."""
import hmac
import json
import os
import time
from datetime import datetime, timezone

import requests
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import predict
from config import MODELS
from features import enrich

KEY = os.environ.get("M8_API_KEY", "")
if len(KEY) < 24:
    raise SystemExit("Set M8_API_KEY to a long random string (at least 24 characters).")
METRICS = json.loads((MODELS / "metrics.json").read_text())
THRESHOLD = float(os.getenv("M8_THRESHOLD", predict.threshold()))
FAPI = "https://fapi.binance.com/fapi/v1"
_CACHE = {}   # (kind, symbol, hour) -> data, refreshed when a new candle closes

app = FastAPI(title="M8 signal model", docs_url=None, redoc_url=None)
http = requests.Session()


def auth(authorization: str = Header("")):
    if not hmac.compare_digest(authorization.encode(), f"Bearer {KEY}".encode()):
        raise HTTPException(401, "Bad or missing API key.")


def cached(kind, symbol, fetch):
    key = (kind, symbol, int(time.time() // 3600))
    if key not in _CACHE:
        if len(_CACHE) > 2000:
            _CACHE.clear()
        _CACHE[key] = fetch()
    return _CACHE[key]


def get(path, **params):
    r = http.get(f"{FAPI}/{path}", params=params, timeout=15)
    if r.status_code == 400:
        raise HTTPException(404, f"Unknown symbol {params.get('symbol')}.")
    r.raise_for_status()
    return r.json()


def klines(symbol):
    """1500 closed 1h candles."""
    def fetch():
        k = get("klines", symbol=f"{symbol}USDT", interval="1h", limit=1500)
        k = [x for x in k if int(x[6]) < time.time() * 1000]                # closed candles only
        return [[float(v) if i else int(v) for i, v in enumerate(x[:11])] for x in k]
    return cached("k", symbol, fetch)


def funding(symbol):
    return cached("f", symbol, lambda: [(int(x["fundingTime"]), float(x["fundingRate"]))
                                        for x in get("fundingRate", symbol=f"{symbol}USDT", limit=10)])


def listed(symbol):
    info = cached("i", "", lambda: {s["symbol"]: s.get("onboardDate") for s in get("exchangeInfo")["symbols"]})
    return info.get(f"{symbol}USDT")


class Req(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z0-9]{2,15}$")
    median_atr_pct: float | None = Field(None, gt=0, lt=1)


@app.get("/health")
def health():
    t = METRICS["summary"].get("trees", {})
    return {"ok": True, "model": "trees (LightGBM + XGBoost)", "threshold": THRESHOLD,
            "test_years": METRICS["test_years"], "test_auc": t.get("test_auc"),
            "bot_avg_r": t.get("bot_avg_r"), "bot_kept_avg_r": t.get("bot_kept_avg_r")}


@app.post("/score", dependencies=[Depends(auth)])
def score(req: Req):
    sym = req.symbol.upper().removesuffix("USDT")
    k, btc = klines(sym), klines("BTC")
    if len(k) < 900:
        raise HTTPException(422, f"{sym} has only {len(k)} hourly candles; at least 900 are needed.")
    last = enrich(predict.frame(k)).iloc[-1]
    p = predict.score(k, btc, funding(sym), listed(sym), req.median_atr_pct)
    return {"symbol": sym, "direction": int(last.cross), "bot_signal": bool(last.signal != 0),
            "p": None if p is None else round(p, 4), "threshold": THRESHOLD,
            "take": None if p is None else bool(p >= THRESHOLD),
            "candle": datetime.fromtimestamp(k[-1][0] / 1000, timezone.utc).isoformat().replace("+00:00", "Z")}
