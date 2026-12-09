"""Dense training: learn from EVERY 1h candle of every coin (~15 million), not only the EMA crosses.
Each candle gets two labels: would a long reach +1R before its stop, would a short. The network (transformer
over 5m candles + CNN over 1h candles + features, features seen from the long side) predicts both. It is then
judged on exactly the EMA-cross rows of dataset.parquet, using the head that matches each cross's direction,
so its results compare directly with train.py's models.

python src/dense.py build   CPU: per-coin shards in DATA_ROOT/dense/ (parallel; fine while train.py runs)
python src/dense.py train   GPU: walk-forward tests on 2025 and 2026 -> MODELS_DIR/dense_metrics.json, dense_*.pt
Settings: DENSE_D (256), DENSE_LAYERS (6), DENSE_EPOCHS (5), DENSE_BATCH (4096), DENSE_STRIDE (1 = every candle)."""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from config import (ATR_STOP_MULT, CANDLES, DATA, DATASET, FEE_PCT, FUNDING, HORIZON, MAX_FEE_R, MIN_CANDLES,
                    MODELS, SEQ5_LEN, SEQ_LEN, START)
from dataset import START_MS, windows
from features import COIN_FEATURES, H1, enrich, outcomes

OUT = DATA / "dense"
TAB = COIN_FEATURES + ["btc_ret_24", "btc_trend", "has_5m"]
STRIDE = int(os.getenv("DENSE_STRIDE", "1"))
TAG = os.getenv("DENSE_TAG", "")                       # name suffix so several dense runs keep their own files
_stop = pd.Timestamp(os.getenv("DENSE_STOP_AT", "2100-01-01T00:00:00Z"))
STOP_AT = (_stop if _stop.tzinfo else _stop.tz_localize("UTC")).timestamp()   # no new epoch after this (UTC)
CFG = dict(d=int(os.getenv("DENSE_D", "256")), layers=int(os.getenv("DENSE_LAYERS", "6")), drop=0.1,
           lr=float(os.getenv("DENSE_LR", "3e-4")), epochs=int(os.getenv("DENSE_EPOCHS", "5")),
           batch=int(os.getenv("DENSE_BATCH", "4096")))
_BTC = {}
ms = lambda t: int(pd.Timestamp(t, tz="UTC").timestamp() * 1000)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- build ----------------
def coin(sym):
    if (OUT / f"{sym}.done").exists():
        return sym, -1
    m = pd.read_parquet(CANDLES / "1h" / f"{sym}.parquet")
    if len(m) < MIN_CANDLES:
        return sym, 0
    fp = FUNDING / f"{sym}.parquet"
    funding = pd.read_parquet(fp) if fp.exists() else None
    listed = m.ts.iat[0] - 365 * 86_400_000 if m.ts.iat[0] < START_MS + 7 * 86_400_000 else None
    m = enrich(m, funding, listed, orient="long").merge(_BTC["ctx"], on="ts", how="left")
    warm = 60 + 4 * 200 + SEQ_LEN
    idx = np.arange(warm, len(m) - HORIZON, STRIDE)
    if not len(idx):
        return sym, 0
    idx = idx[FEE_PCT / (ATR_STOP_MULT * m.atr_pct.to_numpy()[idx]) <= MAX_FEE_R]
    hi, lo, cl, a = (m[k].to_numpy() for k in ("high", "low", "close", "atr"))
    one = np.ones(len(idx), np.int64)
    wl, rl = outcomes(hi, lo, cl, a, idx, one, ATR_STOP_MULT, HORIZON, FEE_PCT)
    ws, rs = outcomes(hi, lo, cl, a, idx, -one, ATR_STOP_MULT, HORIZON, FEE_PCT)
    keep = ~(np.isnan(wl) | np.isnan(ws))
    idx, wl, rl, ws, rs = idx[keep], wl[keep], rl[keep], ws[keep], rs[keep]
    if not len(idx):
        return sym, 0
    rows = m.loc[idx, COIN_FEATURES].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    rows["btc_ret_24"], rows["btc_trend"] = m.btc_ret24.to_numpy()[idx], m.btc_trend4h.to_numpy()[idx]
    rows["symbol"], rows["ts"] = sym, m.ts.to_numpy()[idx]
    rows["win_long"], rows["win_short"] = wl.astype(np.int8), ws.astype(np.int8)
    rows["r_long"], rows["r_short"] = rl.astype(np.float32), rs.astype(np.float32)
    one = np.ones(len(idx), np.int64)
    seq1 = windows(m, idx, one, cl[idx], a[idx], SEQ_LEN)
    p5 = CANDLES / "5m" / f"{sym}.parquet"
    if p5.exists():
        m5 = pd.read_parquet(p5)
        ts5, sig_ts = m5.ts.to_numpy(), m.ts.to_numpy()[idx]
        end5 = np.searchsorted(ts5, sig_ts + H1, "left") - 1
        seq5 = windows(m5, end5, one, cl[idx], a[idx], SEQ5_LEN)
        seq5[(end5 < 0) | (ts5[np.clip(end5, 0, None)] < sig_ts + H1 - 3 * 300_000)] = np.nan
    else:
        seq5 = np.full((len(idx), SEQ5_LEN, 6), np.nan, np.float16)
    rows["has_5m"] = (~np.isnan(seq5[:, -1, 3])).astype(np.int8)
    rows.to_parquet(OUT / f"{sym}.parquet")
    np.save(OUT / f"{sym}.seq1.npy", seq1)
    np.save(OUT / f"{sym}.seq5.npy", seq5)
    (OUT / f"{sym}.done").touch()
    return sym, len(idx)


def _init(ctx):
    _BTC["ctx"] = ctx


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    btc = enrich(pd.read_parquet(CANDLES / "1h" / "BTC.parquet"))
    ctx = pd.DataFrame({"ts": btc.ts, "btc_ret24": np.log(btc.close).diff(24), "btc_trend4h": btc.trend})
    syms = sorted(p.stem for p in (CANDLES / "1h").glob("*.parquet"))
    workers = int(os.getenv("DENSE_WORKERS", max(1, (os.cpu_count() or 2) - 2)))
    log(f"Dense build: {len(syms)} coins, {workers} workers, stride {STRIDE}")
    total = 0
    with Pool(workers, initializer=_init, initargs=(ctx,), maxtasksperchild=20) as pool:
        for i, (sym, n) in enumerate(pool.imap_unordered(coin, syms, chunksize=1), 1):
            total += max(n, 0)
            if i % 25 == 0 or i == len(syms):
                log(f"  {i}/{len(syms)} coins, {total:,} rows so far")
    log(f"Dense build done: {total:,} new rows (coins already built were skipped)")


# ---------------- train ----------------
def load():
    """All shards concatenated, sorted by time; sequences straight into preallocated arrays (no double copy)."""
    syms = sorted(p.name.removesuffix(".done") for p in OUT.glob("*.done"))
    syms = [s for s in syms if (OUT / f"{s}.parquet").exists()]
    parts = [pd.read_parquet(OUT / f"{s}.parquet") for s in syms]
    n = sum(map(len, parts))
    S1 = np.empty((n, SEQ_LEN, 6), np.float16)
    S5 = np.empty((n, SEQ5_LEN, 6), np.float16)
    at = 0
    for s, p in zip(syms, parts):
        k = len(p)
        S1[at:at + k] = np.load(OUT / f"{s}.seq1.npy")
        S5[at:at + k] = np.load(OUT / f"{s}.seq5.npy")
        at += k
    df = pd.concat(parts, ignore_index=True)
    return df, S1, S5


class Net:
    """Built lazily so `build` never imports torch."""
    @staticmethod
    def make(n_tab, cfg):
        import torch
        from torch import nn
        D = cfg["d"]

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(6, D)
                self.pos = nn.Parameter(torch.randn(1, SEQ5_LEN + 1, D) * 0.02)
                self.cls = nn.Parameter(torch.zeros(1, 1, D))
                layer = nn.TransformerEncoderLayer(D, max(4, D // 64), 4 * D, cfg["drop"], batch_first=True,
                                                   norm_first=True, activation="gelu")
                self.enc = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
                self.conv = nn.Sequential(nn.Conv1d(6, 128, 5, padding=2), nn.GELU(),
                                          nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU(),
                                          nn.Conv1d(128, 128, 3, padding=4, dilation=4), nn.GELU(),
                                          nn.AdaptiveAvgPool1d(1), nn.Flatten())
                self.tab = nn.Sequential(nn.Linear(n_tab, 256), nn.GELU(), nn.Dropout(cfg["drop"]))
                w = D + 128 + 256
                self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 512), nn.GELU(), nn.Dropout(cfg["drop"]),
                                          nn.Linear(512, 2))           # [long wins, short wins]

            def forward(self, s5, s1, x):
                h = torch.cat([self.cls.expand(len(s5), -1, -1), self.inp(s5)], 1) + self.pos
                h = self.enc(h)[:, 0]
                return self.head(torch.cat([h, self.conv(s1.transpose(1, 2)), self.tab(x)], 1))

        return M()


def train():
    import torch
    from sklearn.metrics import roc_auc_score
    from torch import nn

    from train import evaluate, pick_threshold   # same scoring as the sweep

    dev = "cuda"
    df, S1, S5 = load()
    log(f"Dense: {len(df):,} rows from {df.symbol.nunique()} coins, cfg {CFG}")
    cross = pd.read_parquet(DATASET)
    ok = (FEE_PCT / (ATR_STOP_MULT * cross.atr_pct) <= MAX_FEE_R).to_numpy()
    cross = cross[ok].reset_index(drop=True)
    pos = df.reset_index()[["symbol", "ts", "index"]].merge(cross[["symbol", "ts"]].reset_index(), on=["symbol", "ts"],
                                                            suffixes=("_dense", "_cross"))
    cross_rows = np.full(len(cross), -1)
    cross_rows[pos.index_cross.to_numpy()] = pos.index_dense.to_numpy()
    log(f"{(cross_rows >= 0).mean():.1%} of the {len(cross):,} cross rows are in the dense data")
    cdir = cross.dir.to_numpy()

    Xn = df[TAB].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    clean = lambda s: np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).clip(-30, 30)
    gS5 = torch.empty(S5.shape, dtype=torch.float16, device=dev)
    gS1 = torch.empty(S1.shape, dtype=torch.float16, device=dev)
    for i in range(0, len(S5), 1_000_000):                      # copy in chunks: keeps host RAM flat
        gS5[i:i + 1_000_000] = torch.as_tensor(clean(S5[i:i + 1_000_000]))
        gS1[i:i + 1_000_000] = torch.as_tensor(clean(S1[i:i + 1_000_000]))
    del S5, S1
    Y = torch.as_tensor(df[["win_long", "win_short"]].to_numpy(np.float32), device=dev)
    ts = df.ts.to_numpy()
    log(f"On the GPU: {torch.cuda.memory_allocated() / 1e9:.0f} GB")
    results = []

    for year in (2025, 2026):
        t0 = ms(f"{year}-01-01")
        v0 = ms(f"{year - 1}-07-01")
        tr = np.flatnonzero(ts < v0 - 3 * 86_400_000)
        va_dense = np.flatnonzero((ts >= v0) & (ts < t0 - 3 * 86_400_000))
        va_dense = np.random.default_rng(0).choice(va_dense, min(len(va_dense), 400_000), replace=False)
        mu, sd = np.nanmean(Xn[tr[::10]], 0), np.nanstd(Xn[tr[::10]], 0) + 1e-6
        X = torch.as_tensor(np.nan_to_num((Xn - mu) / sd).clip(-8, 8), device=dev)
        log(f"===== dense {year}: train {len(tr):,} candles")
        torch.manual_seed(0)
        net = Net.make(X.shape[1], CFG).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=0.05)
        bs = CFG["batch"]
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, CFG["lr"], total_steps=CFG["epochs"] * (len(tr) // bs + 1),
                                                    pct_start=0.05)
        loss_fn = nn.BCEWithLogitsLoss()

        def predict(idx):
            net.eval()
            out = []
            with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                for b in np.array_split(idx, max(1, len(idx) // 32768)):
                    b = torch.as_tensor(b, device=dev)
                    out.append(torch.sigmoid(net(gS5[b].float(), gS1[b].float(), X[b]).float()))
            return torch.cat(out).cpu().numpy()

        def cross_scores():
            """p for every cross row with dense data (head by direction); NaN where missing."""
            have = np.flatnonzero(cross_rows >= 0)
            p2 = predict(cross_rows[have])
            p = np.full(len(cross), np.nan)
            p[have] = np.where(cdir[have] == 1, p2[:, 0], p2[:, 1])
            return p

        yv = Y[torch.as_tensor(va_dense, device=dev)].cpu().numpy()
        best, state = -1, None
        for ep in range(CFG["epochs"]):
            if ep and time.time() > STOP_AT:
                log(f"  stop time reached: keeping the best of {ep} epochs")
                break
            net.train()
            t_ep = time.time()
            perm = torch.as_tensor(np.random.default_rng(ep).permutation(tr), device=dev)
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                with torch.autocast(dev, torch.bfloat16):
                    loss = loss_fn(net(gS5[b].float(), gS1[b].float(), X[b]).float(), Y[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                if (i // bs) % 500 == 0:
                    log(f"  epoch {ep + 1} step {i // bs:,}/{len(perm) // bs:,} loss {loss.item():.4f}")
            pv = predict(va_dense)
            auc = (roc_auc_score(yv[:, 0], pv[:, 0]) + roc_auc_score(yv[:, 1], pv[:, 1])) / 2
            log(f"  epoch {ep + 1}: validation AUC (long/short avg) {auc:.4f}  ({(time.time() - t_ep) / 60:.0f} min)")
            if auc > best:
                best, state = auc, {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        torch.save({"cfg": CFG, "state": state, "mu": mu, "sd": sd, "features": TAB}, MODELS / f"dense{TAG}_{year}.pt")

        p = cross_scores()
        cts = cross.ts.to_numpy()
        va = (cts >= v0) & (cts < t0 - 3 * 86_400_000) & ~np.isnan(p)
        te = (cts >= t0) & (cts < ms(f"{year + 1}-01-01")) & ~np.isnan(p)
        results.append(evaluate(np.nan_to_num(p, nan=0.5), cross, va, te, f"dense{TAG}", str(year)))
        (MODELS / f"dense{TAG}_metrics.json").write_text(json.dumps({"cfg": CFG, "results": results}, indent=1))
        del X, net, opt
        torch.cuda.empty_cache()
    log("Dense training done")


if __name__ == "__main__":
    {"build": build, "train": train}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
