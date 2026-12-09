#!/usr/bin/env bash
# Full pipeline on the GPU server: download -> dataset -> train. Data goes to DATA_ROOT (default ./data).
set -euo pipefail
cd "$(dirname "$0")"
python src/download.py
python src/dataset.py
python src/train.py "$@"
