"""Audit DICHASUS rev2 records and expose lossless physical-array CSI batches."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


N_SUBCARRIERS = 1024
AP_LABELS = ('A', 'B', 'C', 'D')
FEATURES = {
    'csi': tf.io.FixedLenFeature([], tf.string),
    'pos-tachy': tf.io.FixedLenFeature([], tf.string),
    'time': tf.io.FixedLenFeature([], tf.float32),
    'snr': tf.io.FixedLenFeature([], tf.string),
    'gt-interp-age-tachy': tf.io.FixedLenFeature([], tf.float32),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def parse_record(raw_index, record):
    fields = tf.io.parse_single_example(record, FEATURES)
    iq = tf.ensure_shape(tf.io.parse_tensor(fields['csi'], tf.float32), (32, N_SUBCARRIERS, 2))
    return {
        'raw_index': raw_index,
        'csi': tf.complex(iq[..., 0], iq[..., 1]),
        'ue_xyz_m': tf.ensure_shape(tf.io.parse_tensor(fields['pos-tachy'], tf.float64), (3,)),
        'timestamp_s': fields['time'],
        'snr': tf.ensure_shape(tf.io.parse_tensor(fields['snr'], tf.float32), (32,)),
        'tachy_interp_age_s': fields['gt-interp-age-tachy'],
    }


def iter_batches(raw_dir, file_id, mapping, batch_size, *, shifted=False, verify=False):
    """Return raw complex64 CFR as [B,4,2,4,1024] and its original record keys."""
    path = Path(raw_dir) / f'dichasus-{file_id}.tfrecords'
    dataset = tf.data.TFRecordDataset(str(path)).enumerate()
    dataset = dataset.map(parse_record, num_parallel_calls=2).batch(batch_size).prefetch(1)
    inverse = np.argsort(mapping.ravel())
    for batch in dataset.as_numpy_iterator():
        original = batch['csi']
        arranged = np.take(original, mapping, axis=1)
        if verify:
            restored = arranged.reshape(-1, 32, N_SUBCARRIERS)[:, inverse, :]
            np.testing.assert_array_equal(restored.view(np.float32), original.view(np.float32))
        batch['csi'] = np.fft.fftshift(arranged, axes=-1) if shifted else arranged
        batch['snr'] = np.take(batch['snr'], mapping, axis=1)
        batch['file_number'] = np.full(len(original), int(file_id[2:]), dtype=np.uint8)
        yield batch


def geometry_data(spec):
    aps, pairs = [], []
    mapping = np.asarray([ap['assignments'] for ap in spec['antennas']], dtype=np.int64)
    assert mapping.shape == (4, 2, 4) and np.array_equal(np.sort(mapping.ravel()), np.arange(32))
    for ap_index, (label, spec_ap) in enumerate(zip(AP_LABELS, spec['antennas'])):
        center, front, right, up = (np.array(spec_ap[key]) for key in ('location', 'direction', 'rightvector', 'upvector'))
        front_unit, right_unit, up_unit = (v / np.linalg.norm(v) for v in (front, right, up))
        assert np.dot(np.cross(up_unit, front_unit), right_unit) > 0.999
        sx, sy = spec_ap['spacingX'], spec_ap['spacingY']
        coords = np.array([[center + (col - 1.5)*sx*right_unit + (0.5-row)*sy*up_unit
                            for col in range(4)] for row in range(2)])
        aps.append({'ap': label, 'center_m': center.tolist(), 'front': front.tolist(),
                    'right': right.tolist(), 'up': up.tolist(), 'spacing_m': [sx, sy],
                    'channels': mapping[ap_index].tolist(), 'element_xyz_m': coords.tolist()})
        for axis, starts, delta in (
            ('horizontal', [(row, col) for row in range(2) for col in range(3)], (0, 1)),
            ('vertical', [(1, col) for col in range(4)], (-1, 0)),
        ):
            for r0, c0 in starts:
                r1, c1 = r0 + delta[0], c0 + delta[1]
                baseline = coords[r1, c1] - coords[r0, c0]
                np.testing.assert_allclose(baseline, sx*right_unit if axis=='horizontal' else sy*up_unit, atol=1e-12)
                pairs.append(dict(ap=label, axis=axis, from_row=r0, from_col=c0, to_row=r1, to_col=c1,
                                  from_channel=int(mapping[ap_index, r0, c0]), to_channel=int(mapping[ap_index, r1, c1]),
                                  dx_m=baseline[0], dy_m=baseline[1], dz_m=baseline[2]))
    assert len(pairs) == 40
    return mapping, aps, pairs


def output_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_scan(raw_dir, file_id, mapping, batch_size):
    metadata_parts, probes = [], []
    invalid_csi = 0
    for batch in iter_batches(raw_dir, file_id, mapping, batch_size, verify=True):
        values = batch.pop('csi')
        assert values.ndim == 5 and values.shape[1:] == (4, 2, 4, N_SUBCARRIERS) and values.dtype == np.complex64
        invalid_csi += int(np.count_nonzero(~np.isfinite(values).all(axis=(1, 2, 3, 4))))
        if not probes:
            probes.append({**{k: v[:1].copy() for k, v in batch.items()}, 'csi': values[:1].copy()})
        metadata_parts.append(batch)
    probes.append({**{k: v[-1:].copy() for k, v in batch.items()}, 'csi': values[-1:].copy()})
    metadata = {key: np.concatenate([part[key] for part in metadata_parts]) for key in metadata_parts[0]}
    ts = metadata['timestamp_s']
    assert np.array_equal(metadata['raw_index'], np.arange(len(ts))) and np.all(np.diff(ts) >= 0)
    measured = {'file_id': file_id, 'records': len(ts), 'first_timestamp_s': float(ts[0]),
                'last_timestamp_s': float(ts[-1]), 'median_step_ms': float(np.median(np.diff(ts))*1000),
                'duplicate_timestamps': len(ts) - np.unique(ts).size, 'nonfinite_csi_records': invalid_csi,
                'nonfinite_position_records': int((~np.isfinite(metadata['ue_xyz_m']).all(axis=1)).sum()),
                'nonfinite_snr_values': int((~np.isfinite(metadata['snr'])).sum())}
    return metadata, probes, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cfg = load_json(args.config)
    raw_dir = Path(cfg['raw_dir'])
    spec_path = raw_dir / 'spec.json'
    spec = load_json(spec_path)
    mapping, aps, pairs = geometry_data(spec)
    offsets, files, calibration = [], [], []
    for file_id in cfg['files']:
        offset = raw_dir / f'reftx-offsets-dichasus-{file_id}.json'
        values = load_json(offset)
        cpo, sto = np.array(values['cpo']), np.array(values['sto'])
        assert cpo.shape == sto.shape == (32,) and np.isfinite([cpo, sto]).all()
        assert np.allclose([cpo[0], sto[0]], 0.0)
        offsets.append(offset)
        files.append(raw_dir / f'dichasus-{file_id}.tfrecords')
        for (ap, row, col), channel in np.ndenumerate(mapping):
            calibration.append(dict(file_id=file_id, ap=AP_LABELS[ap], row=row, col=col, channel=channel,
                                    cpo_rad=cpo[channel], sto_samples=sto[channel]))
    stride_dir = Path(cfg['stride5_dir'])
    original_sources = [Path(cfg['reproduction_dir']) / name for name in ('main.py', 'preprocess_dichasus.py', 'README.md')]
    hashed_files = [args.config, spec_path, *offsets, *original_sources]
    inputs = [*hashed_files, *files, *stride_dir.glob('*.npy')]
    fingerprint = lambda: {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in inputs}
    file_hashes = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in hashed_files}
    before, hashes = fingerprint(), file_hashes()
    existing = {p.name: {'shape': list((array := np.load(p, mmap_mode='r', allow_pickle=False)).shape),
                         'dtype': str(array.dtype)} for p in stride_dir.glob('*.npy')}
    args.out.mkdir(parents=True, exist_ok=False)
    all_metadata, file_stats, probes = [], [], []
    for file_id in cfg['files']:
        meta, example, measured = summarize_scan(raw_dir, file_id, mapping, cfg['batch_size'])
        all_metadata.append(meta)
        file_stats.append(measured)
        probes.extend(example)
        print(json.dumps(measured), flush=True)
    rows = {key: np.concatenate([part[key] for part in all_metadata]) for key in all_metadata[0]}
    ts = rows['timestamp_s']
    timestamps = np.load(stride_dir / 'timestamps.npy', allow_pickle=False)
    unique, counts = np.unique(ts, return_counts=True)
    old_unique, old_counts = np.unique(timestamps, return_counts=True)
    new_pos = {float(t): i for i, t in enumerate(ts) if counts[np.searchsorted(unique,t)] == 1}
    rows['stride5_index'] = np.full(len(ts), -1, dtype=np.int64)
    for i, stamp in enumerate(timestamps):
        match = new_pos.get(float(stamp))
        if match is not None and old_counts[np.searchsorted(old_unique, stamp)] == 1:
            rows['stride5_index'][match] = i
    for entry in file_stats:
        selector = rows['file_number'] == int(entry['file_id'][2:])
        entry['stride5_exact_matches'] = int(np.count_nonzero((rows['stride5_index'] >= 0) & selector))
    assert before == fingerprint() and hashes == file_hashes()
    np.savez_compressed(args.out / 'all_records_metadata.npz', **rows)
    np.savez_compressed(args.out / 'csi_examples_native.npz',
                        **{key: np.concatenate([p[key] for p in probes]) for key in probes[0]})
    geometry = {'carrier_hz': float(spec['frequency']), 'bandwidth_hz': float(spec['bandwidth']),
                'subcarrier_count': N_SUBCARRIERS, 'aps': aps}
    (args.out / 'geometry.json').write_text(json.dumps(geometry, indent=2)+'\n')
    output_csv(args.out / 'adjacent_pairs.csv', pairs)
    output_csv(args.out / 'element_calibration.csv', calibration)
    bins = np.arange(-N_SUBCARRIERS//2, N_SUBCARRIERS//2)
    delta_hz = float(spec['bandwidth'])/N_SUBCARRIERS
    output_csv(args.out / 'frequency_bins.csv', [dict(shifted_index=i, native_index=int(k % N_SUBCARRIERS),
               signed_bin=k, offset_hz=k*delta_hz, frequency_hz=spec['frequency']+k*delta_hz) for i,k in enumerate(bins)])
    report = {'files': file_stats, 'records': len(ts), 'ordered_csi_shape': [len(ts), 4,2,4,N_SUBCARRIERS],
              'stride5_saved_arrays': existing, 'stride5_exact_matches': int((rows['stride5_index'] >= 0).sum()),
              'subcarrier_spacing_hz': delta_hz, 'native_to_physical_inverse_checks': 'passed for every record',
              'input_file_size_and_mtime': before, 'small_input_sha256': hashes,
              'versions': {'tensorflow': tf.__version__, 'numpy': np.__version__}}
    (args.out/'s1_statistics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('records','ordered_csi_shape','stride5_exact_matches','stride5_saved_arrays')}), flush=True)


if __name__ == '__main__':
    main()
