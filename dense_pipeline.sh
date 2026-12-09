#!/usr/bin/env bash
# Dense training queue: build the every-candle dataset now (CPU, low priority), then train on the GPU as soon as
# the walk-forward sweep (src/train.py) has finished. Log: logs/dense.log. Models: MODELS_DIR (default models-v2).
set -uo pipefail
cd "$(dirname "$0")"
export MODELS_DIR=${MODELS_DIR:-$PWD/models-v2} PYTHONUNBUFFERED=1
echo "=== $(date -u +%FT%TZ) dense build"
nice -n 10 .venv/bin/python src/dense.py build || exit 1
while pgrep -f "src/train.p[y]" >/dev/null; do sleep 120; done
echo "=== $(date -u +%FT%TZ) dense train"
.venv/bin/python src/dense.py train || exit 1
echo "=== $(date -u +%FT%TZ) done"
