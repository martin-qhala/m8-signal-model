"""Tune the tree models the bot serves (XGBoost on the GPU, LightGBM on the CPUs) with a random search.

Each candidate setting is trained once per walk-forward year (config.TEST_YEARS) and scored by its average
VALIDATION AUC across the years; the test years only report how the winner does (never used to choose). The best
XGBoost and best LightGBM settings are then trained on the final split (all data but the last 6 months) and saved
as a serving set in MODELS_DIR/tuned/ (serve.json, lightgbm.txt, xgboost.json), plus the averaged test results.

Run: python src/tune.py            TUNE_TRIALS (default 80) candidates per model, TUNE_HOURS (default 6) time cap"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from config import ATR_STOP_MULT, DATASET, FEE_PCT, MAX_FEE_R, MODELS
from train import TAB, evaluate, folds, log

TRIALS = int(os.getenv("TUNE_TRIALS", "80"))
HOURS = float(os.getenv("TUNE_HOURS", "6"))
OUT = MODELS / os.getenv("TUNE_OUT", "tuned")
WHICH = [m.strip() for m in os.getenv("TUNE_MODELS", "xgboost,lightgbm").split(",")]
SEED = int(os.getenv("TUNE_SEED", "42"))
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = OUT / "trials.jsonl"


def xgb_space(rng):
    return {"max_depth": int(rng.integers(3, 11)), "eta": float(10 ** rng.uniform(-2.2, -1)),
            "subsample": float(rng.uniform(0.5, 1)), "colsample_bytree": float(rng.uniform(0.4, 1)),
            "min_child_weight": float(10 ** rng.uniform(0, 3)), "lambda": float(10 ** rng.uniform(-1, 2)),
            "alpha": float(10 ** rng.uniform(-2, 1)), "gamma": float(rng.choice([0, 0.1, 0.5, 1, 2])),
            "max_bin": int(rng.choice([256, 512, 1024]))}


def lgb_space(rng):
    return {"num_leaves": int(rng.choice([15, 31, 63, 127, 255])), "learning_rate": float(10 ** rng.uniform(-2.2, -1)),
            "min_child_samples": int(10 ** rng.uniform(1.5, 3.5)), "subsample": float(rng.uniform(0.5, 1)),
            "colsample_bytree": float(rng.uniform(0.4, 1)), "reg_lambda": float(10 ** rng.uniform(-1, 2)),
            "reg_alpha": float(10 ** rng.uniform(-2, 1)), "min_split_gain": float(rng.choice([0, 0.01, 0.1]))}


def fit_xgb(p, X, y, tr, va):
    params = {"objective": "binary:logistic", "eval_metric": "auc", "device": "cuda", "tree_method": "hist", **p}
    b = xgb.train(params, xgb.DMatrix(X[tr], y[tr]), 8000, evals=[(xgb.DMatrix(X[va], y[va]), "v")],
                  early_stopping_rounds=300, verbose_eval=False)
    return b, b.predict(xgb.DMatrix(X), iteration_range=(0, b.best_iteration + 1))


def fit_lgb(p, X, y, tr, va):
    m = lgb.LGBMClassifier(n_estimators=8000, subsample_freq=1, verbose=-1, n_jobs=os.cpu_count(), **p)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
    return m, m.predict_proba(X)[:, 1]


def main():
    df = pd.read_parquet(DATASET)
    df = df[(FEE_PCT / (ATR_STOP_MULT * df.atr_pct) <= MAX_FEE_R)].reset_index(drop=True)
    df[TAB] = df[TAB].replace([np.inf, -np.inf], np.nan)
    X, y = df[TAB].to_numpy(np.float32), df.win.to_numpy()
    fs = folds(df.ts.to_numpy())
    years, final = [f for f in fs if f[0] != "final"], next(f for f in fs if f[0] == "final")
    log(f"Tuning on {len(df):,} rows, {len(years)} walk-forward years, up to {TRIALS} trials per model, {HOURS} h cap")
    rng = np.random.default_rng(SEED)
    t_end = time.time() + HOURS * 3600
    best = {"xgboost": (-1, None), "lightgbm": (-1, None)}
    for trial in range(TRIALS):
        if time.time() > t_end:
            log("Time cap reached")
            break
        for name, space, fit in (("xgboost", xgb_space, fit_xgb), ("lightgbm", lgb_space, fit_lgb)):
            if name not in WHICH:
                continue
            p = space(rng)
            t0 = time.time()
            aucs = []
            for _, tr, va, _ in years:
                _, pred = fit(p, X, y, tr, va)
                aucs.append(roc_auc_score(y[va], pred[va]))
            score = float(np.mean(aucs))
            with open(RESULTS, "a") as f:
                f.write(json.dumps({"trial": trial, "model": name, "params": p, "valid_auc": round(score, 5),
                                    "per_year": [round(a, 4) for a in aucs]}) + "\n")
            mark = ""
            if score > best[name][0]:
                best[name], mark = (score, p), "  <- best so far"
            log(f"trial {trial:3d} {name:8s} valid AUC {score:.4f}  ({time.time() - t0:.0f}s){mark}")

    if len(WHICH) < 2:      # a side search: keep its trials and best settings; the main search builds the serving set
        (OUT / "best.json").write_text(json.dumps({k: v for k, v in best.items() if v[1]}, indent=1, default=float))
        log(f"Side search done: {json.dumps({k: round(v[0], 5) for k, v in best.items() if v[1]})}")
        return
    # Report the winners on the test years, then train them on the final split for serving.
    log(f"Best: xgboost {best['xgboost'][0]:.4f}, lightgbm {best['lightgbm'][0]:.4f}. Test-year check:")
    tested = []
    for fold, tr, va, te in years:
        bx, px = fit_xgb(best["xgboost"][1], X, y, tr, va)
        bl, pl = fit_lgb(best["lightgbm"][1], X, y, tr, va)
        for name, p in (("tuned_xgboost", px), ("tuned_lightgbm", pl), ("tuned_trees", (px + pl) / 2)):
            tested.append(evaluate(p, df, va, te, name, fold))
    _, tr, va, _ = final
    bx, px = fit_xgb(best["xgboost"][1], X, y, tr, va)
    bl, pl = fit_lgb(best["lightgbm"][1], X, y, tr, va)
    fin = evaluate((px + pl) / 2, df, va, np.zeros(len(df), bool), "tuned_trees", "final")
    bx.save_model(str(OUT / "xgboost.json"))
    bl.booster_.save_model(str(OUT / "lightgbm.txt"))
    (OUT / "serve.json").write_text(json.dumps({"model": "tuned trees", "features": TAB,
                                                "threshold": fin["threshold"]}, indent=1))
    summ = {}
    for name in ("tuned_xgboost", "tuned_lightgbm", "tuned_trees"):
        rs = [r for r in tested if r["model"] == name]
        summ[name] = {"test_auc": round(float(np.mean([r["test_auc"] for r in rs])), 4),
                      "bot_avg_r": round(float(np.mean([r["bot"]["avg_r"] for r in rs])), 4),
                      "bot_kept_avg_r": round(float(np.mean([r["bot"]["kept_avg_r"] for r in rs if r["bot"]["kept_avg_r"] is not None])), 4),
                      "years": {r["fold"]: {k: r[k] for k in ("test_auc", "bot", "all")} for r in rs}}
    (OUT / "summary.json").write_text(json.dumps({"best_params": {k: v[1] for k, v in best.items()},
                                                  "best_valid_auc": {k: v[0] for k, v in best.items()},
                                                  "test": summ, "final": fin}, indent=1, default=float))
    log(f"Saved the tuned serving set to {OUT}")
    for name, s in summ.items():
        log(f"  {name:15s} test AUC {s['test_auc']}  bot {s['bot_avg_r']:+.3f}R -> {s['bot_kept_avg_r']:+.3f}R")


if __name__ == "__main__":
    main()
