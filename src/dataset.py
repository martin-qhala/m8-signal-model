"""Build the training table: one row per EMA 9/21 cross on 1h candles, every coin (the bot's own signals are the
rows with rule_ok = 1), its features, and what happened next. Also saves, for the neural network, the last
SEQ_LEN 1h candles and the last SEQ5_LEN 5m candles before each row. Coins are processed in parallel.
Run: python src/dataset.py"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from config import (ATR_STOP_MULT, CANDLES, DATASET, FEE_PCT, FUNDING, HORIZON, MAX_FEE_R, MIN_CANDLES, SEQ5_LEN,
                    SEQ_LEN, START)
from features import COIN_FEATURES, H1, enrich, outcomes

START_MS = int(pd.Timestamp(START + "-01", tz="UTC").timestamp() * 1000)
_BTC = {}


def windows(df, ends, d, ref_close, ref_atr, length):
    """(N, length, 6) windows ending at row `ends`: open/high/low/close vs the signal close in ATRs (oriented),
    volume vs the window's mean, taker-buy share - 0.5 (oriented). Rows with too little history are NaN."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    v, tb = df.volume.to_numpy(), df.taker_buy_volume.to_numpy()
    ok = ends >= length - 1
    rows = np.clip(ends[:, None] + np.arange(-length + 1, 1)[None, :], 0, len(df) - 1)
    scale = (ref_atr / d)[:, None]
    hi_side = np.where(d[:, None] == 1, h[rows], l[rows])
    lo_side = np.where(d[:, None] == 1, l[rows], h[rows])
    px = [(x - ref_close[:, None]) / scale for x in (o[rows], hi_side, lo_side, c[rows])]
    vol = v[rows]
    vol = vol / np.maximum(vol.mean(1, keepdims=True), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        tk = np.nan_to_num(tb[rows] / v[rows], nan=0.5) - 0.5
    out = np.stack(px + [vol, tk * d[:, None]], axis=2).astype(np.float16)
    out[~ok] = np.nan
    return out


def coin(sym):
    t0 = time.time()
    m = pd.read_parquet(CANDLES / "1h" / f"{sym}.parquet")
    if len(m) < MIN_CANDLES:
        return None
    fp = FUNDING / f"{sym}.parquet"
    funding = pd.read_parquet(fp) if fp.exists() else None
    listed = m.ts.iat[0] - 365 * 86_400_000 if m.ts.iat[0] < START_MS + 7 * 86_400_000 else None   # older than our data
    m = enrich(m, funding, listed).merge(_BTC["ctx"], on="ts", how="left")
    idx = np.flatnonzero((m.cross != 0).to_numpy())
    idx = idx[(idx >= SEQ_LEN) & (idx < len(m) - HORIZON)]      # need history and a full future window
    fee_r = FEE_PCT / (ATR_STOP_MULT * m.atr_pct.to_numpy()[idx])
    idx = idx[fee_r <= MAX_FEE_R]                                  # the bot skips these (stop too tight for fees)
    if not len(idx):
        return None
    d = m.cross.to_numpy()[idx].astype(np.int64)
    win, r = outcomes(m.high.to_numpy(), m.low.to_numpy(), m.close.to_numpy(), m.atr.to_numpy(), idx, d,
                      ATR_STOP_MULT, HORIZON, FEE_PCT)
    keep = ~np.isnan(win)
    idx, d, win, r = idx[keep], d[keep], win[keep], r[keep]
    rows = m.loc[idx, COIN_FEATURES].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    rows["btc_ret_24"] = m.btc_ret24.to_numpy()[idx] * d
    rows["btc_trend"] = m.btc_trend4h.to_numpy()[idx] * d
    rows["symbol"], rows["ts"], rows["win"], rows["r"] = sym, m.ts.to_numpy()[idx], win.astype(np.int8), r
    close, a = m.close.to_numpy()[idx], m.atr.to_numpy()[idx]
    seq1 = windows(m, idx, d, close, a, SEQ_LEN)

    p5 = CANDLES / "5m" / f"{sym}.parquet"
    if p5.exists():
        m5 = pd.read_parquet(p5)
        ts5 = m5.ts.to_numpy()
        sig_ts = m.ts.to_numpy()[idx]
        end5 = np.searchsorted(ts5, sig_ts + H1, "left") - 1     # last 5m candle closed by the 1h close
        seq5 = windows(m5, end5, d, close, a, SEQ5_LEN)
        stale = (end5 < 0) | (ts5[np.clip(end5, 0, None)] < sig_ts + H1 - 3 * 300_000)   # gap in 5m data
        seq5[stale] = np.nan
    else:
        seq5 = np.full((len(idx), SEQ5_LEN, 6), np.nan, np.float16)
    rows["has_5m"] = (~np.isnan(seq5[:, -1, 3])).astype(np.int8)
    print(f"{sym:>12}: {len(idx):7,} rows  {time.time() - t0:5.1f}s", flush=True)
    return rows, seq1, seq5


def _init(ctx):
    _BTC["ctx"] = ctx


def main():
    import features
    btc = features.enrich(pd.read_parquet(CANDLES / "1h" / "BTC.parquet"))
    ctx = pd.DataFrame({"ts": btc.ts, "btc_ret24": np.log(btc.close).diff(24), "btc_trend4h": btc.trend})
    syms = sorted(p.stem for p in (CANDLES / "1h").glob("*.parquet"))
    print(f"{len(syms)} coins, {os.cpu_count()} CPU cores", flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(ctx,)) as pool:
        parts = [p for p in pool.imap_unordered(coin, syms, chunksize=1) if p is not None]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    seq1 = np.concatenate([p[1] for p in parts])
    seq5 = np.concatenate([p[2] for p in parts])
    df["vol_rel"] = df.atr_pct / df.groupby(df.ts // 86_400_000).atr_pct.transform("median")   # vs that day's coins
    order = np.argsort(df.ts.to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    df.to_parquet(DATASET)
    np.save(DATASET.with_suffix(".seq1.npy"), seq1[order])
    np.save(DATASET.with_suffix(".seq5.npy"), seq5[order])
    s = df[df.rule_ok == 1]
    print(f"\n{len(df):,} rows from {df.symbol.nunique()} coins ({df.has_5m.mean():.0%} with 5m candles), "
          f"{len(s):,} are the bot's own signals.\nReached +1R: all {df.win.mean():.1%}, bot signals {s.win.mean():.1%}. "
          f"Average result: all {df.r.mean():+.3f}R, bot signals {s.r.mean():+.3f}R")
    print(f"Sequences: 1h {seq1.shape} {seq1.nbytes / 1e9:.1f} GB, 5m {seq5.shape} {seq5.nbytes / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
