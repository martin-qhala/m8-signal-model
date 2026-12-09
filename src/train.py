"""Walk-forward training on the GPU.

For each test year (config.TEST_YEARS): train on everything before it (minus a 6-month validation window and a
3-day gap so no trade overlaps), pick settings and the score cut-off on validation, then report on the year.
Models per year:
  lightgbm  - trees on the features table (CPU)
  xgboost   - trees on the features table (GPU)
  nn:<cfg>  - transformer over the last 12h of 5m candles + CNN over the last 64 1h candles + the features
              (GPU), a sweep of sizes x random seeds; the config with the best average VALIDATION score is
              reported (test years are never used to choose)
  trees     - average of lightgbm and xgboost (what the API serves: CPU only)
  ensemble  - average of trees and the best nn config
Then FINAL: the same models trained on all data but the last 6 months, saved to models/ for the API.

Run: python src/train.py                 full sweep (hours on an H200)
     SWEEP=quick python src/train.py     2 small configs x 1 seed (minutes)
     NN=0 python src/train.py            trees only"""
import itertools
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from config import ATR_STOP_MULT, DATASET, FEE_PCT, MAX_FEE_R, MODELS, TEST_YEARS, VALID_MONTHS
from features import FEATURES

TAB = FEATURES + ["has_5m"]
SWEEP = os.getenv("SWEEP", "full")
USE_NN = os.getenv("NN", "1") != "0"
GAP_MS = 3 * 86_400_000
MODELS.mkdir(exist_ok=True)
LOG = MODELS / "runs.jsonl"
ms = lambda t: int(pd.Timestamp(t).timestamp() * 1000)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- splits and scoring ----------------
def folds(ts):
    out = []
    for y in TEST_YEARS:
        t0, t1 = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        v0 = t0 - pd.DateOffset(months=VALID_MONTHS)
        if ts.max() < ms(t0) + 30 * 86_400_000:
            continue
        out.append((str(y), ts < ms(v0) - GAP_MS, (ts >= ms(v0)) & (ts < ms(t0) - GAP_MS), (ts >= ms(t0)) & (ts < ms(t1))))
    end = pd.Timestamp(int(ts.max()), unit="ms", tz="UTC")
    v0 = end - pd.DateOffset(months=VALID_MONTHS)
    out.append(("final", ts < ms(v0) - GAP_MS, ts >= ms(v0), np.zeros(len(ts), bool)))
    return out


def pick_threshold(p, r, min_keep=0.2):
    """Score cut-off with the best average result on validation, keeping at least min_keep of trades."""
    best = (r.mean(), float(np.min(p)))
    for t in np.quantile(p, np.linspace(0, 1 - min_keep, 41)):
        k = p >= t
        best = max(best, (r[k].mean(), float(t)))
    return best[1]


def evaluate(p, df, va, te, name, fold):
    thr = pick_threshold(p[va], df.r.to_numpy()[va])
    out = {"fold": fold, "model": name, "threshold": round(thr, 5),
           "valid_auc": round(roc_auc_score(df.win.to_numpy()[va], p[va]), 4)}
    if te.any():
        d = df[te].assign(p=p[te])
        out["test_auc"] = round(roc_auc_score(d.win, d.p), 4)
        for label, g in (("all", d), ("bot", d[d.rule_ok == 1])):
            k = g[g.p >= thr]
            out[label] = {"n": len(g), "avg_r": round(g.r.mean(), 4), "kept": len(k),
                          "kept_avg_r": round(k.r.mean(), 4) if len(k) else None}
    with open(LOG, "a") as f:
        f.write(json.dumps(out) + "\n")
    t = f"test AUC {out['test_auc']}  bot {out['bot']['avg_r']:+.3f}R -> {(out['bot']['kept_avg_r'] or 0):+.3f}R " \
        f"({out['bot']['kept']}/{out['bot']['n']})  all {out['all']['avg_r']:+.3f}R -> " \
        f"{(out['all']['kept_avg_r'] or 0):+.3f}R ({out['all']['kept']}/{out['all']['n']})" if te.any() else ""
    log(f"[{fold}] {name:28s} valid AUC {out['valid_auc']}  {t}")
    return out


# ---------------- trees ----------------
def fit_lgb(X, y, tr, va):
    m = lgb.LGBMClassifier(n_estimators=5000, learning_rate=0.02, num_leaves=63, min_child_samples=500,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
                           n_jobs=os.cpu_count())
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(300, verbose=False)])
    return m, m.predict_proba(X)[:, 1]


def fit_xgb(X, y, tr, va):
    dtr, dva, dall = xgb.DMatrix(X[tr], y[tr]), xgb.DMatrix(X[va], y[va]), xgb.DMatrix(X)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "device": "cuda", "tree_method": "hist",
              "max_depth": 7, "eta": 0.02, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 50,
              "lambda": 5.0, "max_bin": 512}
    b = xgb.train(params, dtr, 8000, evals=[(dva, "valid")], early_stopping_rounds=300, verbose_eval=False)
    return b, b.predict(dall, iteration_range=(0, b.best_iteration + 1))


# ---------------- neural network ----------------
def nn_configs():
    if SWEEP == "quick":
        return [dict(d=128, layers=2, lr=1e-3, drop=0.1)], [0]
    grid = [dict(d=d, layers=L, lr=lr, drop=dr) for d, L, lr, dr in
            itertools.product([128, 256], [4, 8], [3e-4, 1e-3], [0.1])]
    grid += [dict(d=384, layers=8, lr=3e-4, drop=0.15), dict(d=512, layers=6, lr=2e-4, drop=0.2)]
    return grid, [0, 1, 2]


def fit_nn(cfg, seed, data, tr, va):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    S5, S1, X, y = data["S5"], data["S1"], data["X"], data["y"]
    D = cfg["d"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(S5.shape[2], D)
            self.pos = nn.Parameter(torch.randn(1, S5.shape[1] + 1, D) * 0.02)
            self.cls = nn.Parameter(torch.zeros(1, 1, D))
            layer = nn.TransformerEncoderLayer(D, max(4, D // 64), 4 * D, cfg["drop"], batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, cfg["layers"])
            self.conv = nn.Sequential(nn.Conv1d(S1.shape[2], 128, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU(),
                                      nn.Conv1d(128, 128, 3, padding=4, dilation=4), nn.GELU(),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.tab = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Dropout(cfg["drop"]))
            self.head = nn.Sequential(nn.LayerNorm(D + 128 + 256), nn.Linear(D + 128 + 256, 256), nn.GELU(),
                                      nn.Dropout(cfg["drop"]), nn.Linear(256, 1))

        def forward(self, s5, s1, x):
            h = torch.cat([self.cls.expand(len(s5), -1, -1), self.inp(s5)], 1) + self.pos
            h = self.enc(h)[:, 0]
            return self.head(torch.cat([h, self.conv(s1.transpose(1, 2)), self.tab(x)], 1)).squeeze(1)

    net = Net().to(dev)
    epochs, bs = (6 if SWEEP == "quick" else 14), 2048
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.05)
    tri, vai = np.flatnonzero(tr), np.flatnonzero(va)
    steps = epochs * (len(tri) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    batch = lambda b: (S5[b].float(), S1[b].float(), X[b])

    def predict(idx):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            for b in np.array_split(idx, max(1, len(idx) // 16384)):
                b = torch.as_tensor(b, device=dev)
                out.append(torch.sigmoid(net(*batch(b)).float()))
        return torch.cat(out).cpu().numpy()

    yv = data["y_np"][vai]
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.as_tensor(np.random.permutation(tri), device=dev)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            with torch.autocast(dev, torch.bfloat16):
                loss = loss_fn(net(*batch(b)), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        auc = roc_auc_score(yv, predict(vai))
        if auc > best:
            best, bad = auc, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(state)
    return net, predict(np.arange(len(X))), best


def gpu_data(df, seq1, seq5, tr):
    import torch
    Xn = df[TAB].to_numpy(np.float32)
    mu, sd = np.nanmean(Xn[tr], 0), np.nanstd(Xn[tr], 0) + 1e-6
    Xn = np.nan_to_num((Xn - mu) / sd).clip(-8, 8)
    t = lambda a, dt: torch.as_tensor(a, device="cuda", dtype=dt)
    clean = lambda s: np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).clip(-30, 30)
    return {"S5": t(clean(seq5), torch.float16), "S1": t(clean(seq1), torch.float16), "X": t(Xn, torch.float32),
            "y": t(df.win.to_numpy(np.float32), torch.float32), "y_np": df.win.to_numpy(), "mu": mu, "sd": sd}


# ---------------- main ----------------
def main():
    df = pd.read_parquet(DATASET)
    seq1 = np.load(DATASET.with_suffix(".seq1.npy"), mmap_mode="r")
    seq5 = np.load(DATASET.with_suffix(".seq5.npy"), mmap_mode="r")
    ok = (FEE_PCT / (ATR_STOP_MULT * df.atr_pct) <= MAX_FEE_R).to_numpy()   # the bot skips stops too tight for fees
    if not ok.all():
        log(f"Dropping {(~ok).sum():,} rows whose fees exceed {MAX_FEE_R}R (dead or illiquid coins)")
        df, seq1, seq5 = df[ok].reset_index(drop=True), seq1[ok], seq5[ok]
    df[TAB] = df[TAB].replace([np.inf, -np.inf], np.nan)
    X, y = df[TAB].to_numpy(np.float32), df.win.to_numpy()
    log(f"{len(df):,} rows, {df.symbol.nunique()} coins, sweep={SWEEP}, nn={USE_NN}")
    if USE_NN:
        import torch
        log(f"GPU: {torch.cuda.get_device_name()}  {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
        seq1, seq5 = np.asarray(seq1), np.asarray(seq5)
    LOG.unlink(missing_ok=True)
    results, configs = [], (nn_configs() if USE_NN else ([], []))

    for fold, tr, va, te in folds(df.ts.to_numpy()):
        log(f"===== {fold}: train {tr.sum():,}  valid {va.sum():,}  test {te.sum():,}")
        preds = {}
        lm, preds["lightgbm"] = fit_lgb(X, y, tr, va)
        xm, preds["xgboost"] = fit_xgb(X, y, tr, va)
        preds["trees"] = (preds["lightgbm"] + preds["xgboost"]) / 2
        for k in ("lightgbm", "xgboost", "trees"):
            results.append(evaluate(preds[k], df, va, te, k, fold))

        if USE_NN:
            data = gpu_data(df, seq1, seq5, tr)
            grid, seeds = configs
            nn_best = (-1, None, None, None)
            for ci, cfg in enumerate(grid):
                ps, vals, nets = [], [], []
                for seed in seeds:
                    t0 = time.time()
                    net, p, vauc = fit_nn(cfg, seed, data, tr, va)
                    ps.append(p)
                    vals.append(vauc)
                    nets.append(net)
                    log(f"[{fold}] nn cfg{ci} {cfg} seed {seed}: valid AUC {vauc:.4f}  ({time.time() - t0:.0f}s)")
                p = np.mean(ps, 0)
                name = f"nn:cfg{ci}"
                r = evaluate(p, df, va, te, name, fold)
                r["cfg"] = cfg
                results.append(r)
                if r["valid_auc"] > nn_best[0]:
                    nn_best = (r["valid_auc"], ci, p, nets)
            preds["nn_best"] = nn_best[2]
            results.append(evaluate(preds["nn_best"], df, va, te, "nn_best", fold))
            preds["ensemble"] = (preds["trees"] + preds["nn_best"]) / 2
            results.append(evaluate(preds["ensemble"], df, va, te, "ensemble", fold))

        if fold == "final":
            import torch
            lm.booster_.save_model(str(MODELS / "lightgbm.txt"))
            xm.save_model(str(MODELS / "xgboost.json"))
            thr = next(r["threshold"] for r in results if r["fold"] == "final" and r["model"] == "trees")
            serve = {"model": "trees", "features": TAB, "threshold": thr}
            (MODELS / "serve.json").write_text(json.dumps(serve, indent=1))
            if USE_NN:
                torch.save({"cfg": configs[0][nn_best[1]], "states": [n.state_dict() for n in nn_best[3]],
                            "mu": data["mu"], "sd": data["sd"], "features": TAB}, MODELS / "nn.pt")
        if USE_NN:
            del data
            torch.cuda.empty_cache()

    summarise(results)


def summarise(results):
    """Average over the test years per model, plus each year, into models/metrics.json."""
    tested = [r for r in results if "test_auc" in r]
    table = {}
    for name in dict.fromkeys(r["model"] for r in tested):
        rs = [r for r in tested if r["model"] == name]
        mean = lambda f: round(float(np.mean([f(r) for r in rs if f(r) is not None])), 4)
        table[name] = {"test_auc": mean(lambda r: r["test_auc"]), "valid_auc": mean(lambda r: r["valid_auc"]),
                       "bot_avg_r": mean(lambda r: r["bot"]["avg_r"]),
                       "bot_kept_avg_r": mean(lambda r: r["bot"]["kept_avg_r"]),
                       "all_avg_r": mean(lambda r: r["all"]["avg_r"]),
                       "all_kept_avg_r": mean(lambda r: r["all"]["kept_avg_r"]),
                       "years": {r["fold"]: {k: r[k] for k in ("test_auc", "bot", "all")} for r in rs}}
    out = {"test_years": TEST_YEARS, "summary": table,
           "final": [r for r in results if r["fold"] == "final"]}
    (MODELS / "metrics.json").write_text(json.dumps(out, indent=1))
    log("Average over test years (bot signals: no filter -> with filter):")
    for name, t in sorted(table.items(), key=lambda kv: -kv[1]["valid_auc"]):
        log(f"  {name:12s} test AUC {t['test_auc']}  bot {t['bot_avg_r']:+.3f}R -> {t['bot_kept_avg_r']:+.3f}R  "
            f"all {t['all_avg_r']:+.3f}R -> {t['all_kept_avg_r']:+.3f}R")


if __name__ == "__main__":
    main()
