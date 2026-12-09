"""Download Binance USDT-perpetual history from the public archive (data.binance.vision, no API key):
1h candles, 5m candles and funding rates, every coin. Saves one parquet per coin and kind.
Run: python src/download.py            (all kinds)
     python src/download.py 1h funding (only some)
Files already downloaded are skipped, so it can be re-run to resume or to add new months."""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

from config import CANDLES, CORE, COINS, FUNDING, RAW, START

ARCHIVE = "https://data.binance.vision/data/futures/um/monthly"
KLINE_COLS = ["ts", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
              "taker_buy_volume", "taker_buy_quote", "ignore"]
KINDS = ["1h", "5m", "funding"]


def coins():
    if COINS == "core":
        return CORE
    if COINS != "all":
        return [c.strip().upper() for c in COINS.split(",") if c.strip()]
    info = requests.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=30).json()["symbols"]
    out = [s["baseAsset"] if s["symbol"] == s["baseAsset"] + "USDT" else s["symbol"].removesuffix("USDT")
           for s in info if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT"
           and s.get("underlyingType") == "COIN" and s["symbol"].endswith("USDT")]
    return sorted(set(out))


def months():
    y, m = map(int, START.split("-"))
    today = date.today()
    while (y, m) < (today.year, today.month):     # the current month has no monthly file yet
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def url(kind, sym, month):
    if kind == "funding":
        return f"{ARCHIVE}/fundingRate/{sym}USDT/{sym}USDT-fundingRate-{month}.zip"
    return f"{ARCHIVE}/klines/{sym}USDT/{kind}/{sym}USDT-{kind}-{month}.zip"


def fetch(kind, sym, month, session):
    out = RAW / kind / sym / f"{month}.csv"
    miss = out.with_suffix(".none")
    if out.exists():
        return out
    if miss.exists() and month < max(months()):    # known gap (not listed yet); the newest month is re-checked
        return None
    for attempt in range(4):
        try:
            r = session.get(url(kind, sym, month), timeout=120)
            break
        except requests.RequestException:
            if attempt == 3:
                raise
    out.parent.mkdir(parents=True, exist_ok=True)
    if r.status_code == 404:
        miss.touch()
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        out.write_bytes(z.read(z.namelist()[0]))
    return out


def load_klines(path):
    df = pd.read_csv(path, header=None, names=KLINE_COLS, low_memory=False)
    if not str(df.iloc[0, 0]).isdigit():           # newer files have a header row
        df = df.iloc[1:]
    df = df.astype({c: "float64" for c in KLINE_COLS if c != "ts"}).assign(ts=df.ts.astype("int64"))
    df.loc[df.ts > 10**14, "ts"] //= 1000          # guard against microsecond timestamps
    return df[["ts", "open", "high", "low", "close", "volume", "taker_buy_volume"]]


def load_funding(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"calc_time": "ts", "last_funding_rate": "rate"})
    df = df.dropna(subset=["ts", "rate"])
    return pd.DataFrame({"ts": df.ts.astype("int64"), "rate": df.rate.astype("float64")})


def save(kind, sym, files):
    files = sorted(files)
    if not files:
        return 0
    df = pd.concat(map(load_funding if kind == "funding" else load_klines, files))
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    dest = FUNDING / f"{sym}.parquet" if kind == "funding" else CANDLES / kind / f"{sym}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest)
    return len(df)


def main():
    kinds = [k for k in sys.argv[1:] if k in KINDS] or KINDS
    syms = coins()
    print(f"{len(syms)} coins, {', '.join(kinds)}, from {START}", flush=True)
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=160))
        for kind in kinds:
            jobs = [(kind, s, m) for s in syms for m in months()]
            with ThreadPoolExecutor(int(os.getenv("DL_THREADS", "128"))) as pool:
                got = list(pool.map(lambda j: (j[1], fetch(*j, session)), jobs))
            by = {}
            for s, p in got:
                if p:
                    by.setdefault(s, []).append(p)
            with ThreadPoolExecutor(16) as pool:
                rows = list(pool.map(lambda s: save(kind, s, by.get(s, [])), syms))
            have = sum(1 for n in rows if n)
            print(f"{kind}: {have} coins, {sum(rows):,} rows", flush=True)


if __name__ == "__main__":
    main()
