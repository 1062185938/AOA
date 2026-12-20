#!/usr/bin/env bash
set -euo pipefail
while [[ ! -s S5B_REPORT.md ]]; do
    ps -p "$(cat run01/suite.pid)" -o args= | rg -q 'bash run_suite.sh' || exit 1
    sleep 5
done
/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python -B verify_s5b.py
/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python -B package_s5b.py
printf 'done\n'