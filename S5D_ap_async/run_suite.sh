#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
data_python=${DATA_PYTHON:-/home/dianci/miniconda3/envs/channelcharting-preprocess/bin/python}
train_python=${TRAIN_PYTHON:-/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ ! -s run01/preparation.json || ! -s run01/perturbations.npz ]]; then
    CUDA_VISIBLE_DEVICES=-1 "$data_python" -B -u prepare_async.py
fi
"$train_python" -B -u report_async.py --direction-only
if [[ ! -s run01/training_complete.json ]]; then
    "$train_python" -B -u train_async.py
fi
"$train_python" -B -u report_async.py
