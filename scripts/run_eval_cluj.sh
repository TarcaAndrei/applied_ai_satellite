#!/usr/bin/env bash
# Evaluate all model runs on hand-labelled Cluj images, logging to runs/eval_cluj.log.
#   tmux new -d -s eval_cluj "bash scripts/run_eval_cluj.sh"                 # 2018-08-10
#   tmux new -d -s eval_cluj "bash scripts/run_eval_cluj.sh --dates 2018-08-10 2025-08-28"
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=${PY:-$HOME/venv/bin/python}
"$PY" -m scripts.eval_cluj "$@" 2>&1 | tee runs/eval_cluj.log
