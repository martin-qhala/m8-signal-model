#!/usr/bin/env bash
# Unattended big run on the GPU server: wait for any running download, then download (resume), dataset, train.
# Output: logs/pipeline.log; models go to MODELS_DIR (default models-v2, so the live API's models/ is untouched).
set -uo pipefail
cd "$(dirname "$0")"
export MODELS_DIR=${MODELS_DIR:-$PWD/models-v2} PYTHONUNBUFFERED=1
PY=.venv/bin/python
while pgrep -f "src/download.py" >/dev/null; do sleep 60; done
echo "=== $(date -u +%FT%TZ) download (resume)";  $PY src/download.py || exit 1
echo "=== $(date -u +%FT%TZ) dataset";           $PY src/dataset.py  || exit 1
echo "=== $(date -u +%FT%TZ) train (SWEEP=${SWEEP:-full})"; $PY src/train.py || exit 1
echo "=== $(date -u +%FT%TZ) done"
