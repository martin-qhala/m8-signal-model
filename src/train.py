"""Train two models on the same rows and compare them on data they never saw:
  1. LightGBM on the features table (fast, runs on any CPU: this is the one meant for the bot)
  2. A small neural network (1D convolution over the last 64 candles + the features) on the GPU
Run: python src/train.py   (python src/train.py --no-nn skips the network)"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import DATASET, MODELS, TRAIN_END, VALID_END
from features import FEATURES

ms = lambda d: int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)


def split(df):
    tr = df.ts < ms(TRAIN_END)
    va = (df.ts >= ms(TRAIN_END)) & (df.ts < ms(VALID_END))
    return tr.to_numpy(), va.to_numpy(), (df.ts >= ms(VALID_END)).to_numpy()


def pick_threshold(p, r, min_keep=0.2):
    """Score cut-off with the best average result on the validation months, keeping at least min_keep of trades."""
    best = (r.mean(), 0.0)
    for t in np.quantile(p, np.linspace(0, 1 - min_keep, 41)):
        k = p >= t
        best = max(best, (r[k].mean(), float(t)))
    return best[1]


def report(name, p, df, mask, thr):
    d = df[mask].assign(p=p[mask])
    out = {"auc": round(roc_auc_score(d.win, d.p), 4), "threshold": round(thr, 4)}
    for label, g in (("all_crosses", d), ("bot_signals", d[d.rule_ok == 1])):
        k = g[g.p >= thr]
        out[label] = {"trades": len(g), "avg_r": round(g.r.mean(), 4), "total_r": round(g.r.sum(), 1),
                      "kept": len(k), "kept_avg_r": round(k.r.mean(), 4) if len(k) else None,
                      "kept_total_r": round(k.r.sum(), 1)}
    print(f"\n{name}  test AUC {out['auc']}  (0.5 = guessing)")
    for label in ("all_crosses", "bot_signals"):
        o = out[label]
        print(f"  {label:12s} without model: {o['trades']:6,} trades, avg {o['avg_r']:+.3f}R, total {o['total_r']:+.1f}R"
              f"  | with model: {o['kept']:6,} trades, avg {(o['kept_avg_r'] or 0):+.3f}R, total {o['kept_total_r']:+.1f}R")
    return out


def train_lgb(df, tr, va):
    X, y = df[FEATURES], df.win
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    print(f"LightGBM: {m.best_iteration_} trees")
    imp = pd.Series(m.booster_.feature_importance("gain"), FEATURES).sort_values(ascending=False)
    print("Most useful features:", ", ".join(imp.index[:8]))
    return m, m.predict_proba(X)[:, 1]


def train_nn(df, seq, tr, va):
    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nNeural network on {torch.cuda.get_device_name() if dev == 'cuda' else 'CPU'}")
    X = df[FEATURES].to_numpy(np.float32)
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
    X = np.nan_to_num((X - mu) / sd).clip(-6, 6)
    S = np.nan_to_num(seq.astype(np.float32)).clip(-20, 20)
    S = np.ascontiguousarray(S.transpose(0, 2, 1))              # (N, channels, time)
    y = df.win.to_numpy(np.float32)

    class Net(nn.Module):
        def __init__(self, c, f):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(c, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=2, dilation=1), nn.GELU(),
                nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(64 + f, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))

        def forward(self, s, x):
            return self.head(torch.cat([self.conv(s), x], 1)).squeeze(1)

    T = lambda a: torch.tensor(a, device=dev)
    St, Xt, yt = T(S), T(X), T(y)
    tri, vai = np.flatnonzero(tr), np.flatnonzero(va)
    net = Net(S.shape[1], X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(idx):
        net.eval()
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            out = [torch.sigmoid(net(St[b], Xt[b]).float()) for b in np.array_split(idx, max(1, len(idx) // 8192))]
        return torch.cat(out).cpu().numpy()

    best, state, bad = 0, None, 0
    for epoch in range(40):
        net.train()
        for b in np.array_split(np.random.permutation(tri), max(1, len(tri) // 1024)):
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                loss = loss_fn(net(St[b], Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = roc_auc_score(y[vai], predict(vai))
        print(f"  epoch {epoch + 1:2d}  validation AUC {auc:.4f}")
        if auc > best:
            best, bad = auc, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad == 6:
                break
    net.load_state_dict(state)
    torch.save({"state": state, "mu": mu, "sd": sd, "features": FEATURES}, MODELS / "nn.pt")
    return predict(np.arange(len(df)))


def main():
    df = pd.read_parquet(DATASET)
    tr, va, te = split(df)
    print(f"Rows  train {tr.sum():,}  validation {va.sum():,}  test {te.sum():,}")
    MODELS.mkdir(exist_ok=True)
    results = {}

    model, p = train_lgb(df, tr, va)
    thr = pick_threshold(p[va], df.r.to_numpy()[va])
    results["lightgbm"] = report("LightGBM", p, df, te, thr)
    model.booster_.save_model(str(MODELS / "lightgbm.txt"))

    if "--no-nn" not in sys.argv:
        p2 = train_nn(df, np.load(DATASET.with_suffix(".seq.npy")), tr, va)
        thr2 = pick_threshold(p2[va], df.r.to_numpy()[va])
        results["neural_net"] = report("Neural network", p2, df, te, thr2)

    results["splits"] = {"train_before": TRAIN_END, "validation_until": VALID_END,
                         "test_from": VALID_END, "test_until": str(pd.to_datetime(df.ts.max(), unit="ms").date())}
    (MODELS / "metrics.json").write_text(json.dumps(results, indent=1))
    print(f"\nSaved models and metrics to {MODELS}")


if __name__ == "__main__":
    main()
