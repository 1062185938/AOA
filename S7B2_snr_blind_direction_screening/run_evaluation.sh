#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>evaluation.lock
flock -n 9 || exit 0
if test -s run01/pipeline_complete; then
    exit 0
fi
py=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
until test -s run01/progress.json; do
    if grep -q Traceback training.log; then
        echo 'Training stopped before producing a final manifest.' >&2
        exit 1
    fi
    sleep 5
done
"$py" -B -u evaluate_s7b2.py
"$py" -B -u report_s7b2.py
date -Is > run01/pipeline_complete
