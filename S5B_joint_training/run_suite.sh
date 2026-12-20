#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin=${PYTHON_BIN:-/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python}
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID

"$python_bin" -B -u run_s5b.py --phase scan
"$python_bin" -B -u run_s5b.py --phase formal &
train_pid=$!
"$python_bin" -B -u evaluate_s5b.py --watch &
eval_pid=$!
trap 'kill "$train_pid" "$eval_pid" 2>/dev/null || true' INT TERM
if ! wait "$train_pid"; then
    kill "$eval_pid" 2>/dev/null || true
    wait "$eval_pid" 2>/dev/null || true
    exit 1
fi
wait "$eval_pid"
"$python_bin" -B plot_s5b.py
"$python_bin" -B report_s5b.py
