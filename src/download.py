"""Download 1h USDT-perpetual candles from Binance's public archive (data.binance.vision, no API key)
and save one parquet per coin. Run: python src/download.py"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

from config import CANDLES, RAW, START, SYMBOLS

BASE = "https://data.binance.vision/data/futures/um/monthly/klines/{s}USDT/1h/{s}USDT-1h-{m}.zip"
COLS = ["ts", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
        "taker_buy_volume", "taker_buy_quote", "ignore"]


def months():
    y, m = map(int, START.split("-"))
    today = date.today()
    while (y, m) < (today.year, today.month):     # the current month has no monthly file yet
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch(sym, month, session):
    out = RAW / sym / f"{month}.csv"
    if out.exists():
        return out
    r = session.get(BASE.format(s=sym, m=month), timeout=60)
    if r.status_code == 404:
        return None                                # coin not listed yet
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        data = z.read(z.namelist()[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return out


def load_csv(path):
    df = pd.read_csv(path, header=None, names=COLS)
    if not str(df.iloc[0, 0]).isdigit():           # newer files have a header row
        df = df.iloc[1:]
    df = df.astype({c: "float64" for c in COLS if c != "ts"}).assign(ts=df.ts.astype("int64"))
    df.loc[df.ts > 10**14, "ts"] //= 1000          # guard against microsecond timestamps
    return df[["ts", "open", "high", "low", "close", "volume", "taker_buy_volume"]]


def main():
    CANDLES.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m) for s in SYMBOLS for m in months()]
    with requests.Session() as session, ThreadPoolExecutor(16) as pool:
        paths = list(pool.map(lambda j: (j[0], fetch(*j, session)), jobs))
    for sym in SYMBOLS:
        files = sorted(p for s, p in paths if s == sym and p)
        if not files:
            print(f"{sym}: no data")
            continue
        df = pd.concat(map(load_csv, files)).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        df.to_parquet(CANDLES / f"{sym}.parquet")
        print(f"{sym}: {len(df):,} candles  {pd.to_datetime(df.ts.iloc[0], unit='ms'):%Y-%m-%d} -> "
              f"{pd.to_datetime(df.ts.iloc[-1], unit='ms'):%Y-%m-%d}")


if __name__ == "__main__":
    main()
