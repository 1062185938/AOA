#!/usr/bin/env bash
set -euo pipefail
stride=$1
run=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$run/../.." && pwd)
processed=/mnt/sda2/mydata/ChannelCharting_RealWorld_processed/rev2-sto-corrected
raw=/mnt/sda2/mydata/CSI_data
python="$HOME/miniconda3/envs/channelcharting-preprocess/bin/python"
target="$processed/stride$stride"

trap 'code=$?; printf "%d\n" "$code" > "$run/preprocess-stride$stride.exit"' EXIT
cd "$repo"
if [ -e "$target" ] || [ -L "$target" ]; then
    printf 'Output already exists: %s\n' "$target" >&2
    exit 1
fi
stage=$(mktemp -d "$processed/.stride$stride.XXXXXXXX")
printf 'Started %s\nStaging %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$stage"
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 OPENBLAS_NUM_THREADS=2
/usr/bin/time -f 'Time %e s, peak RSS %M KiB' \
    "$python" -B -u preprocess_dichasus.py --dataset-dir "$raw" --output-dir "$stage" --stride "$stride" --compensate-global-sto
"$python" -I -B -u - "$stage" <<'PY'
from pathlib import Path
import sys
import numpy as np

path = Path(sys.argv[1])
H = np.load(path / "H.npy", mmap_mode="r")
t = np.load(path / "timestamps.npy")
ue = np.load(path / "UE_pos.npy")
ap = np.load(path / "AP_pos.npy")
boxes = np.load(path / "bounding_boxes_APs.npy")
shapes = {"H": (H.shape, H.dtype.name), "timestamps": t.shape, "UE_pos": ue.shape, "AP_pos": ap.shape, "boxes": boxes.shape}
sample_count = len(t)
assert sample_count > 1000 and H.shape == (sample_count, 32, 13) and H.dtype == np.complex64
assert ue.shape == (sample_count, 3) and ap.shape == (4, 3) and boxes.shape == (4, 2, 2)
assert all(np.isfinite(a).all() for a in (H, t, ue, ap, boxes))
assert np.all(t[1:] >= t[:-1])
print(f"Validated arrays: {shapes}")
print(f"Timestamp range: {t[0]:.3f} to {t[-1]:.3f} seconds")
print(f"Storage: {sum(f.stat().st_size for f in path.glob('*.npy')) / 2**20:.2f} MiB")
PY
mv -T -n -- "$stage" "$target"
test ! -e "$stage"
printf 'Finished %s\nVerified output %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$target"
