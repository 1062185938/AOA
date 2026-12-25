#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>training.lock
flock -n 9 || exit 0
if test -s run01/training_complete; then
    exit 0
fi
py=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
if ! test -s run01/input_audit.json; then
    "$py" -B -u prepare_s7b2.py
fi
if ! test -s run01/selection.json; then
    "$py" -B -u train_s7b2.py pilot
fi
"$py" -B -u train_s7b2.py formal
date -Is > run01/training_complete
