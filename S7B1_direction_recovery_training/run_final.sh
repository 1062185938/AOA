#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>pipeline.lock
flock -n 9 || exit 0
if test -s run01/pipeline_complete; then
    exit 0
fi
py=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
until test -s run01/pilot_decision.json; do
    pid=$(cat pilot.pid)
    if ! ps -p "$pid" -o stat= | grep -qv '^Z'; then
        echo "The pilot stopped before publishing its decision." >&2
        exit 1
    fi
    sleep 5
done
if "$py" -B -c 'import json,sys; sys.exit(0 if json.load(open("run01/pilot_decision.json"))["expand"] else 1)'; then
    "$py" -B -u train_s7b1.py formal >> formal.log 2>&1 &
    train_pid=$!
    while ! test -s run01/progress.json && kill -0 "$train_pid" 2>/dev/null; do
        sleep 4
    done
    if ! test -s run01/progress.json; then
        wait "$train_pid"
        exit 1
    fi
    "$py" -B -u evaluate_s7b1.py >> evaluation.log 2>&1 &
    evaluation_pid=$!
    if ! wait "$train_pid"; then
        kill -TERM "$evaluation_pid" 2>/dev/null || true
        exit 1
    fi
    wait "$evaluation_pid"
fi
"$py" -B -u report_s7b1.py >> report.log 2>&1
date -Is > run01/pipeline_complete
