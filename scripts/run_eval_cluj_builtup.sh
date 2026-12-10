#!/usr/bin/env bash
# Residential / Industrial / Highway / Other eval of all model runs, logging to runs/eval_cluj_builtup.log.
#   tmux new -d -s eval_builtup "bash scripts/run_eval_cluj_builtup.sh"                 # 2018-08-10
#   tmux new -d -s eval_builtup "bash scripts/run_eval_cluj_builtup.sh --dates 2018-08-10 2025-08-28"
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=${PY:-$HOME/venv/bin/python}
"$PY" -m scripts.eval_cluj_builtup "$@" 2>&1 | tee runs/eval_cluj_builtup.log
