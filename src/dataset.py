"""Build the training table: one row per EMA 9/21 cross on 1h candles (the bot's own signals are the rows with
rule_ok = 1), its features, and what happened next. Also saves the last SEQ_LEN candles of each row for the
neural network. Run: python src/dataset.py"""
import numpy as np
import pandas as pd

from config import ATR_STOP_MULT, CANDLES, DATASET, FEE_PCT, HORIZON, SEQ_LEN, SYMBOLS
from features import FEATURES, enrich, outcome


def sequence(m, i, d):
    """Last SEQ_LEN candles before and including i, scaled by price and ATR so every coin looks alike.
    Channels: open/high/low/close vs the signal close (in ATRs, oriented), volume vs its mean, taker share."""
    w = m.iloc[i - SEQ_LEN + 1: i + 1]
    c, a = m.close.iat[i], m.atr.iat[i]
    px = (w[["open", "high", "low", "close"]].to_numpy() - c) / a * d
    if d == -1:
        px = px[:, [0, 2, 1, 3]]                      # for shorts, the low is the "high" side
    vol = (w.volume / w.volume.mean()).to_numpy()[:, None]
    tk = ((w.taker_buy_volume / w.volume.replace(0, np.nan)).fillna(0.5).to_numpy()[:, None] - 0.5) * d
    return np.concatenate([px, vol, tk], axis=1).astype(np.float16)


def main():
    btc = enrich(pd.read_parquet(CANDLES / "BTC.parquet"))
    btc_ctx = pd.DataFrame({"ts": btc.ts, "btc_ret24": np.log(btc.close).diff(24), "btc_trend4h": btc.trend})
    rows, seqs = [], []
    for sym in SYMBOLS:
        p = CANDLES / f"{sym}.parquet"
        if not p.exists():
            continue
        m = enrich(pd.read_parquet(p)).merge(btc_ctx, on="ts", how="left")
        arr = {k: m[k].to_numpy() for k in ("high", "low", "close", "atr")}
        idx = np.flatnonzero((m.cross != 0).to_numpy())
        idx = idx[(idx >= SEQ_LEN) & (idx < len(m) - HORIZON)]   # need history and a full future window
        for i in idx:
            d = int(m.cross.iat[i])
            win, r = outcome(arr, i, d, ATR_STOP_MULT, HORIZON, FEE_PCT)
            if np.isnan(win):
                continue
            row = m.loc[i, FEATURES[:-3]].to_dict()
            row.update(symbol=sym, ts=int(m.ts.iat[i]), win=int(win), r=r,
                       btc_ret_24=m.btc_ret24.iat[i] * d, btc_trend=m.btc_trend4h.iat[i] * d)
            rows.append(row)
            seqs.append(sequence(m, i, d))
        print(f"{sym}: {len(idx):,} candidates")
    df = pd.DataFrame(rows)
    df["vol_rel"] = df.atr_pct / df.groupby(df.ts // 86_400_000).atr_pct.transform("median")   # vs that day's coins
    order = np.argsort(df.ts.to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    df.to_parquet(DATASET)
    np.save(DATASET.with_suffix(".seq.npy"), np.stack(seqs)[order])
    s = df[df.rule_ok == 1]
    print(f"\n{len(df):,} rows, {len(s):,} are the bot's own signals. "
          f"Reached +1R: all {df.win.mean():.1%}, bot signals {s.win.mean():.1%}. "
          f"Average result: all {df.r.mean():+.3f}R, bot signals {s.r.mean():+.3f}R")


if __name__ == "__main__":
    main()
