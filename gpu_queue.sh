#!/usr/bin/env bash
# After the sweep and the first dense run: tune the served tree models (XGBoost GPU + LightGBM CPU) and train a
# bigger dense transformer at the same time. Everything stops starting new work at STOP_AT (GPU shuts down later).
set -uo pipefail
cd "$(dirname "$0")"
export MODELS_DIR=${MODELS_DIR:-$PWD/models-v2} PYTHONUNBUFFERED=1
STOP_AT=${STOP_AT:-2026-12-10T16:00:00Z}
while pgrep -f "src/train.p[y]|dense_pipeline.s[h]|src/dense.p[y]" >/dev/null; do sleep 120; done
echo "=== $(date -u +%FT%TZ) tune (GPU XGBoost + CPU LightGBM) and big dense, stop at $STOP_AT"
hours=$(python3 -c "import datetime as d;print(max(0.5,(d.datetime.fromisoformat('$STOP_AT'.replace('Z','+00:00'))-d.datetime.now(d.timezone.utc)).total_seconds()/3600-1.5))")
TUNE_HOURS=$hours TUNE_TRIALS=400 .venv/bin/python src/tune.py > logs/tune.log 2>&1 &
DENSE_TAG=_big DENSE_D=384 DENSE_LAYERS=8 DENSE_EPOCHS=6 DENSE_STOP_AT=$STOP_AT .venv/bin/python src/dense.py train > logs/dense_big.log 2>&1 &
wait
echo "=== $(date -u +%FT%TZ) done"
