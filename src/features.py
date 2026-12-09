"""Indicators and signal rules copied from the bot's strategy.py (keep them in step), plus the model's features.
Every feature uses only data that existed when the signal candle closed: no look-ahead."""
import numpy as np
import pandas as pd
from numba import njit

H1, H4 = 3_600_000, 14_400_000
EMA_FAST, EMA_SLOW, TREND_FAST, TREND_SLOW = 9, 21, 50, 200
ADX_MIN, RSI_LONG, RSI_SHORT = 22.0, (50, 70), (30, 50)

COIN_FEATURES = ["dir", "rule_ok", "rsi", "adx", "atr_pct", "ema_gap", "trend_agree", "dist_ema50_4h",
                 "dist_ema200_4h", "ret_1", "ret_4", "ret_24", "ret_72", "vol_ratio", "taker_4", "taker_24",
                 "rvol_24", "rvol_ratio", "range_pos_24", "hour", "dow", "funding", "funding_3", "age_days"]
FEATURES = COIN_FEATURES + ["btc_ret_24", "btc_trend", "vol_rel"]


# ---------- indicators (same as strategy.py) ----------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    a = atr(df, n)
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def to_4h(m):
    """Binance 4h candles (aligned to 00:00 UTC) from 1h candles; incomplete 4h candles dropped."""
    g = m.assign(ts=m.ts // H4 * H4).groupby("ts")
    h = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
              volume=("volume", "sum"), n=("close", "size")).reset_index()
    return h[h.n == 4].drop(columns="n").reset_index(drop=True)


def trend_4h(h):
    """4h trend (+1/-1/0) and EMAs, with the time each 4h candle closed."""
    ef, es = ema(h.close, TREND_FAST), ema(h.close, TREND_SLOW)
    t = pd.Series(0, index=h.index)
    t[(ef > es) & (h.close > ef)] = 1
    t[(ef < es) & (h.close < ef)] = -1
    t.iloc[:TREND_SLOW] = 0
    return pd.DataFrame({"avail": h.ts + H4, "trend": t, "ema50_4h": ef, "ema200_4h": es})


def enrich(m, funding=None, listed_ms=None, orient="cross"):
    """1h candles (+ optional funding history: ts, rate) -> indicators, the bot's signal, EMA-cross candidates
    and the coin's features. listed_ms = when the coin was listed (default: its first candle). One row per candle.
    orient="cross": features point the way of each EMA cross (NaN elsewhere); "long": every row as seen by a long."""
    m = m.copy().reset_index(drop=True)
    m["avail"] = m.ts + H1
    m = pd.merge_asof(m, trend_4h(to_4h(m)), on="avail", direction="backward")
    m["trend"] = m.trend.fillna(0)
    if funding is not None and len(funding):
        f = funding.sort_values("ts").assign(funding_3=lambda x: x.rate.rolling(3, min_periods=1).mean())
        m = pd.merge_asof(m, f.rename(columns={"ts": "avail", "rate": "f_last"})[["avail", "f_last", "funding_3"]],
                          on="avail", direction="backward")
    else:
        m["f_last"], m["funding_3"] = np.nan, np.nan
    f, s = ema(m.close, EMA_FAST), ema(m.close, EMA_SLOW)
    m["cross"] = np.where((f.shift() <= s.shift()) & (f > s), 1, np.where((f.shift() >= s.shift()) & (f < s), -1, 0))
    m["rsi"], m["adx"], m["atr"] = rsi(m.close), adx(m), atr(m)
    longs = (m.trend == 1) & (m.cross == 1) & m.rsi.between(*RSI_LONG, inclusive="neither") & (m.adx >= ADX_MIN)
    shorts = (m.trend == -1) & (m.cross == -1) & m.rsi.between(*RSI_SHORT, inclusive="neither") & (m.adx >= ADX_MIN)
    m["signal"] = np.where(longs, 1, np.where(shorts, -1, 0))
    m.loc[: 60 + 4 * TREND_SLOW, ["signal", "cross"]] = 0          # warm-up (200 4h candles)

    d = m.cross.replace(0, np.nan) if orient == "cross" else pd.Series(1.0, index=m.index)   # feature direction
    lc = np.log(m.close)
    m["dir"] = m.cross if orient == "cross" else 1
    m["rule_ok"] = (m.signal != 0).astype(int)
    m["atr_pct"] = m.atr / m.close
    m["ema_gap"] = (f - s) / m.atr * d
    m["trend_agree"] = m.trend * d
    m["dist_ema50_4h"] = (m.close - m.ema50_4h) / m.atr * d
    m["dist_ema200_4h"] = (m.close - m.ema200_4h) / m.atr * d
    for n in (1, 4, 24, 72):
        m[f"ret_{n}"] = lc.diff(n) * d
    m["vol_ratio"] = m.volume / m.volume.rolling(24).mean()
    for n in (4, 24):
        m[f"taker_{n}"] = (m.taker_buy_volume.rolling(n).sum() / m.volume.rolling(n).sum() - 0.5) * d
    r = lc.diff()
    m["rvol_24"] = r.rolling(24).std()
    m["rvol_ratio"] = m.rvol_24 / r.rolling(168).std()
    lo, hi = m.low.rolling(24).min(), m.high.rolling(24).max()
    m["range_pos_24"] = ((m.close - lo) / (hi - lo) - 0.5) * d
    t = pd.to_datetime(m.ts, unit="ms")
    m["hour"], m["dow"] = t.dt.hour, t.dt.dayofweek
    m["funding"] = m.f_last * d * 1e4                                 # basis points; + = this side pays
    m["funding_3"] = m.funding_3 * d * 1e4
    first = m.ts.iat[0] if listed_ms is None else listed_ms
    m["age_days"] = ((m.ts - first) / 86_400_000).clip(0, 365)      # days since listing, capped (new coins are wild)
    return m


@njit(cache=True)
def outcomes(hi, lo, cl, atr_, idx, dirs, atr_mult, horizon, fee_pct):
    """Replay the bot's exits from each candidate's close. Returns (reached +1R before the stop, result in R).
    Stop 1.5 ATR; at +1R close half and move the stop to breakeven + 0.1R; trail 1R behind the best price
    from +1.5R; target 3R. When a candle touches both the stop and a target, the stop is assumed (cautious)."""
    n = len(idx)
    win, res_out = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        i, d = idx[k], dirs[k]
        entry, R = cl[i], atr_mult * atr_[i]
        if not R > 0:
            continue
        stop, best, half, res, done = entry - d * R, 0.0, False, 0.0, False
        last = min(i + horizon, len(cl) - 1)
        for j in range(i + 1, last + 1):
            worst_r = (lo[j] - entry) / R if d == 1 else (entry - hi[j]) / R
            best_r = (hi[j] - entry) / R if d == 1 else (entry - lo[j]) / R
            stop_r = (stop - entry) / R * d
            if worst_r <= stop_r:
                res += (0.5 if half else 1.0) * stop_r
                done = True
                break
            best = max(best, best_r)
            if not half and best >= 1.0:
                half, res = True, 0.5
                stop = entry + d * 0.1 * R
            if best >= 1.5:
                stop = entry + d * max((stop - entry) * d / R, best - 1.0) * R
            if best >= 3.0:
                res += 0.5 * 3.0
                done = True
                break
        if not done:
            res += (0.5 if half else 1.0) * (cl[last] - entry) / R * d
        win[k], res_out[k] = 1.0 if half else 0.0, res - fee_pct * entry / R
    return win, res_out
