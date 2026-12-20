#!/usr/bin/env bash
set -euo pipefail
p=$(cat run01/package.pid)
if ps -p "$p" -o args= | rg -q 'bash run01/verify_and_package.sh'; then kill -TERM "$p"; fi
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python_bin=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
"$python_bin" -B -m unittest -v test_alignment
"$python_bin" -B - <<'PY'
from pathlib import Path
import numpy as np
from train_s5b import read_npz
changed=[]
for path in sorted(Path('run01/formal/B1-none-Q0-h0-v0').glob('seed*/prediction.npz')):
    d=read_npz(path)
    assert d['xy'].shape==(3336,2)
    if d['b2_xy'].shape[1]==3:
        np.testing.assert_allclose(d['b2_xy'][:,2],1.,atol=1e-12)
        d['b2_xy']=d['b2_xy'][:,:2]
        tmp=path.with_name('repair.partial.npz')
        np.savez_compressed(tmp,**d)
        tmp.replace(path)
        changed.append(str(path))
    assert d['b2_xy'].shape==(3336,2)
print(f'Corrected the homogeneous column in {len(changed)} saved B2 predictions',flush=True)
PY
"$python_bin" -B -u evaluate_s5b.py --watch
"$python_bin" -B plot_s5b.py
"$python_bin" -B report_s5b.py
"$python_bin" -B verify_s5b.py
"$python_bin" -B package_s5b.py