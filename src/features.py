"""Indicators and signal rules copied from the bot's strategy.py (keep them in step), plus the model's features.
Every feature uses only candles that had closed at signal time: no look-ahead."""
import numpy as np
import pandas as pd

H1, H4 = 3_600_000, 14_400_000
EMA_FAST, EMA_SLOW, TREND_FAST, TREND_SLOW = 9, 21, 50, 200
ADX_MIN, RSI_LONG, RSI_SHORT = 22.0, (50, 70), (30, 50)

FEATURES = ["dir", "rule_ok", "rsi", "adx", "atr_pct", "ema_gap", "trend_agree", "dist_ema50_4h",
            "dist_ema200_4h", "ret_1", "ret_4", "ret_24", "ret_72", "vol_ratio", "taker_4", "taker_24",
            "rvol_24", "rvol_ratio", "range_pos_24", "hour", "dow", "btc_ret_24", "btc_trend", "vol_rel"]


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


def enrich(m):
    """1h candles -> indicators, the bot's signal, and EMA-cross candidates. Rows stay one per candle."""
    m = m.copy().reset_index(drop=True)
    m["avail"] = m.ts + H1
    m = pd.merge_asof(m, trend_4h(to_4h(m)), on="avail", direction="backward")
    m["trend"] = m.trend.fillna(0)
    f, s = ema(m.close, EMA_FAST), ema(m.close, EMA_SLOW)
    m["cross"] = np.where((f.shift() <= s.shift()) & (f > s), 1, np.where((f.shift() >= s.shift()) & (f < s), -1, 0))
    m["rsi"], m["adx"], m["atr"] = rsi(m.close), adx(m), atr(m)
    longs = (m.trend == 1) & (m.cross == 1) & m.rsi.between(*RSI_LONG, inclusive="neither") & (m.adx >= ADX_MIN)
    shorts = (m.trend == -1) & (m.cross == -1) & m.rsi.between(*RSI_SHORT, inclusive="neither") & (m.adx >= ADX_MIN)
    m["signal"] = np.where(longs, 1, np.where(shorts, -1, 0))
    m.loc[: 60 + 4 * TREND_SLOW, ["signal", "cross"]] = 0          # warm-up (200 4h candles)

    d = m.cross.replace(0, np.nan)                                    # direction for oriented features
    lc = np.log(m.close)
    m["dir"] = m.cross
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
    return m


def outcome(m, i, d, atr_mult, horizon, fee_pct):
    """Replay the bot's exits from candle i's close. Returns (reached +1R before the stop, result in R).
    Stop 1.5 ATR; at +1R close half and move the stop to breakeven + 0.1R; trail 1R behind the best price
    from +1.5R; target 3R. When a candle touches both the stop and a target, the stop is assumed (cautious)."""
    hi, lo, cl = m["high"], m["low"], m["close"]
    entry, R = cl[i], atr_mult * m["atr"][i]
    if not R > 0:
        return np.nan, np.nan
    stop, best, half, res = entry - d * R, 0.0, False, 0.0
    for j in range(i + 1, min(i + 1 + horizon, len(cl))):
        worst_r = (lo[j] - entry) / R if d == 1 else (entry - hi[j]) / R
        best_r = (hi[j] - entry) / R if d == 1 else (entry - lo[j]) / R
        stop_r = (stop - entry) / R * d
        if worst_r <= stop_r:
            res += (0.5 if half else 1.0) * stop_r
            break
        best = max(best, best_r)
        if not half and best >= 1.0:
            half, res = True, 0.5 * 1.0
            stop = entry + d * 0.1 * R
        if best >= 1.5:
            stop = entry + d * max((stop - entry) * d / R, best - 1.0) * R
        if best >= 3.0:
            res += 0.5 * 3.0
            break
    else:
        last = min(i + horizon, len(cl) - 1)
        res += (0.5 if half else 1.0) * (cl[last] - entry) / R * d
    return float(half), res - fee_pct * entry / R
