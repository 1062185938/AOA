#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>levels.lock
flock -n 9 || exit 0
root=run01/homogeneous
if test -s "$root/training_complete"; then exit 0; fi
py=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
until test -s run01/training_complete; do
    if grep -q Traceback training.log; then exit 1; fi
    sleep 6
done
if ! test -s "$root/selection.json"; then
    "$py" -B -u same_level_s7b2.py pilot
fi
"$py" -B -u same_level_s7b2.py formal
date -Is > "$root/training_complete"
