"""Phase and projected AoA audit for the predeclared cf02 pilot."""

import argparse
from collections import Counter
import csv
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


LIGHT_SPEED = 299_792_458
METHODS = ('raw_cfr', 'reftx_cfr', 'reftx_peak_tap')
N_FFT = 1024


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def array_geometry(spec):
    arrays = spec['antennas']
    mapping = np.array([ap['assignments'] for ap in arrays], dtype=int)
    right = unit_rows([ap['rightvector'] for ap in arrays])
    up = unit_rows([ap['upvector'] for ap in arrays])
    front = unit_rows([ap['direction'] for ap in arrays])
    if mapping.shape != (4, 2, 4) or not np.array_equal(np.sort(mapping.ravel()), np.arange(32)):
        raise ValueError('Expected four 2x4 arrays using every RF channel exactly once')
    if not np.all(np.sum(np.cross(up, front) * right, axis=1) > 0.999):
        raise ValueError('Unexpected handedness in the published array metadata')
    return {
        'mapping': mapping, 'right': right, 'front': front, 'up': up,
        'centers': np.array([ap['location'] for ap in arrays]),
        'spacing': np.array([ap['spacingX'] for ap in arrays]),
        'names': [ap['name'] for ap in arrays],
    }


def pair_phase(array_csi):
    """Each adjacent pair is conjugate(left) * right, in front-view order."""
    cross = np.conj(array_csi[:, :, :-1, :]) * array_csi[:, :, 1:, :]
    magnitude = np.abs(cross)
    valid = np.isfinite(magnitude) & (magnitude > 0)
    unit = np.divide(cross, magnitude, out=np.zeros_like(cross), where=valid)
    mean = unit.sum(axis=(1, 2, 3)) / np.maximum(valid.sum(axis=(1, 2, 3)), 1)
    phase = np.where(np.abs(mean) > 1e-12, np.angle(mean), np.nan)
    pair_means = unit.sum(axis=3)
    pair = np.where(np.abs(pair_means) > 1e-12, np.angle(pair_means), np.nan)
    return phase, np.abs(mean), pair.reshape(len(mean), 6)


def projected_angle(phase, spatial_wavenumber):
    return np.rad2deg(np.arcsin(np.clip(phase / spatial_wavenumber, -1, 1)))


def verify_estimator(spatial_wavenumber):
    injected = np.array([-50., -15., 27., 60.])
    slope = spatial_wavenumber * np.sin(np.deg2rad(injected))
    fields = np.exp(1j * (slope[:, None, None, None] * np.arange(4)[None, None, :, None]
                          + np.array([0.2, 1.7])[None, :, None, None]
                          + np.arange(16)[None, None, None, :] * 0.71))
    phase, coherence, _ = pair_phase(fields)
    np.testing.assert_allclose(projected_angle(phase, spatial_wavenumber), injected, atol=1e-10)
    np.testing.assert_allclose(coherence, 1.0, atol=1e-10)
    zero_phase, _, _ = pair_phase(np.zeros_like(fields))
    assert np.isnan(zero_phase).all()


def estimate(csi, mapping, correction, spatial_wavenumber, frequency_slice, tap_slice):
    """This function consumes CSI and fixed array metadata only."""
    shifted = np.fft.fftshift(csi, axes=-1)
    calibrated = shifted * correction
    increment = np.angle(np.sum(shifted[:, 1:] * shifted[:, :-1].conj(), dtype=np.complex128))
    aligned = calibrated * np.exp(-1j * increment * np.arange(N_FFT))
    cir = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(aligned, axes=-1), axis=-1), axes=-1)
    tap_window = cir[mapping][..., tap_slice]
    power = np.sum(np.abs(tap_window) ** 2, axis=(1, 2))
    peak = power.argmax(axis=-1)
    common_tap = np.take_along_axis(tap_window, peak[:, None, None, None], axis=-1)
    peak_fraction = power[np.arange(len(peak)), peak] / np.maximum(power.sum(axis=1), 1e-30)
    fields = (shifted[mapping][..., frequency_slice], calibrated[mapping][..., frequency_slice], common_tap)
    results = []
    for method, input_csi in zip(METHODS, fields):
        phase, coherence, six_phases = pair_phase(input_csi)
        results.append((method, phase, projected_angle(phase, spatial_wavenumber), coherence, six_phases))
    return results, peak + tap_slice.start, peak_fraction


def reference(position, geometry, spatial_wavenumber):
    delta = position - geometry['centers']
    distance = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, distance[:, None], out=np.full_like(delta, np.nan), where=distance[:, None] > 0)
    right_mu = np.sum(direction * geometry['right'], axis=1)
    front_mu = np.sum(direction * geometry['front'], axis=1)
    truth = np.rad2deg(np.arcsin(np.clip(right_mu, -1, 1)))
    return distance, truth, right_mu * spatial_wavenumber, front_mu


def index_lookup(config):
    times = np.load(config['stride5_timestamps'], allow_pickle=False)
    values, counts = np.unique(times, return_counts=True)
    duplicates = set(values[counts > 1].tolist())
    lookup = {float(t): i for i, t in enumerate(times) if t not in duplicates}
    charts = {}
    for method in ('b1', 'p2'):
        (file,) = glob.glob(config[f'{method}_test_chart'])
        with np.load(file, allow_pickle=False) as chart:
            indices = chart['sample_indices']
            if np.any((indices < 0) | (indices >= times.size)) or np.unique(indices).size != indices.size:
                raise ValueError(f'Invalid test indices in {file}')
            charts[method] = (file, set(indices.tolist()))
    return lookup, duplicates, charts


def tf_tensor(example, key, dtype):
    return tf.io.parse_tensor(example[key].bytes_list.value[0], out_type=dtype).numpy()


def circ_degrees(angle):
    return np.rad2deg(np.angle(np.exp(1j * angle)))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_row(rows, coverage_base):
    error = np.array([item['aoa_error_deg'] for item in rows])
    phase = np.array([item['phase_error_deg'] for item in rows])
    truth = np.array([item['ref_projected_deg'] for item in rows])
    estimated = np.array([item['estimated_projected_deg'] for item in rows])
    coherence = np.array([item['phase_coherence'] for item in rows])
    pair_errors = [float(item[f'pair_{i}_error_deg']) for item in rows for i in range(6)]
    pair_errors = np.array(pair_errors)[np.isfinite(pair_errors)]
    n = len(error)
    return {
        'n': n, 'coverage': n / coverage_base if coverage_base else 0.0,
        'mae_deg': float(np.mean(np.abs(error))) if n else None,
        'median_abs_deg': float(np.median(np.abs(error))) if n else None,
        'p95_abs_deg': float(np.percentile(np.abs(error), 95)) if n else None,
        'within_10_deg': float(np.mean(np.abs(error) <= 10)) if n else None,
        'within_20_deg': float(np.mean(np.abs(error) <= 20)) if n else None,
        'median_coherence': float(np.median(coherence)) if n else None,
        'broadside_mae_deg': float(np.mean(np.abs(truth))) if n else None,
        'rho_pearson': float(np.corrcoef(truth, estimated)[0, 1])
        if n > 2 and np.std(truth) > 0 and np.std(estimated) > 0 else None,
        'phase_mae_deg': float(np.mean(np.abs(phase))) if n else None,
        'pair_phase_mae_deg': float(np.mean(np.abs(pair_errors))) if pair_errors.size else None,
    }


def summaries(measurements, names, threshold):
    rows = []
    for method in METHODS:
        method_rows = [item for item in measurements if item['method'] == method]
        for ap in ('ALL', *names):
            selected = [item for item in method_rows if ap == 'ALL' or item['ap'] == ap]
            valid = [item for item in selected if np.isfinite(item['aoa_error_deg'])]
            front = [item for item in valid if item['ref_front_cos'] > 0]
            high = [item for item in valid if item['phase_coherence'] >= threshold]
            groups = [('all', valid, len(selected)), ('front_geometry', front, len(selected)),
                      ('high_coherence', high, len(selected))]
            groups += [(f'time_quarter_{q}', [x for x in valid if x['time_quarter'] == q],
                        sum(x['time_quarter'] == q for x in selected)) for q in range(1, 5)]
            for group, subset, count in groups:
                rows.append({'method': method, 'ap': ap, 'group': group, **metric_row(subset, count)})
    return rows


def snapshot(paths):
    return {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    if config['stage'] != 1 or config['file_id'] != 'cf02':
        raise ValueError('This stage is scoped to cf02')
    raw = Path(config['raw_dir'])
    file_id = config['file_id']
    source = raw / f'dichasus-{file_id}.tfrecords'
    spec_path = raw / 'spec.json'
    offsets_path = raw / f'reftx-offsets-dichasus-{file_id}.json'
    spec = read_json(spec_path)
    offsets = read_json(offsets_path)
    geometry = array_geometry(spec)
    lookup, duplicates, charts = index_lookup(config)
    tracked_inputs = [source, spec_path, offsets_path, Path(config['stride5_timestamps'])]
    tracked_inputs.extend(Path(path) for path, _ in charts.values())
    before = snapshot(tracked_inputs)
    frequency = float(spec['frequency'])
    wavelength = LIGHT_SPEED / frequency
    wavenumber = 2 * np.pi * geometry['spacing'] / wavelength
    verify_estimator(wavenumber)
    cpo, sto = np.asarray(offsets['cpo']), np.asarray(offsets['sto'])
    if cpo.shape != (32,) or sto.shape != (32,) or not np.isfinite([cpo, sto]).all():
        raise ValueError('Invalid REFTX calibration vectors')
    correction = np.exp(1j * (cpo[:, None] + 2 * np.pi * sto[:, None] * np.arange(N_FFT) / N_FFT))
    bins = slice(*config['subcarrier_slice_shifted'])
    taps = slice(*config['tap_slice_shifted'])
    step, offset = config['raw_index_step'], config['raw_index_offset']
    assert 0 <= offset < step and 0 <= bins.start < bins.stop <= N_FFT and 0 <= taps.start < taps.stop <= N_FFT
    args.out.mkdir(parents=True, exist_ok=False)
    samples, measurements = [], []
    raw_time_counts = Counter()
    count = 0
    previous_time = -np.inf
    for raw_idx, serialized in enumerate(tf.data.TFRecordDataset(str(source)).as_numpy_iterator()):
        count = raw_idx + 1
        fields = tf.train.Example.FromString(serialized).features.feature
        timestamp = float(fields['time'].float_list.value[0])
        if not np.isfinite(timestamp) or timestamp < previous_time:
            raise ValueError(f'Invalid timestamp at raw index {raw_idx}')
        raw_time_counts[timestamp] += 1
        previous_time = timestamp
        if raw_idx % step != offset:
            continue
        raw_csi = tf_tensor(fields, 'csi', tf.float32)
        if raw_csi.shape != (32, N_FFT, 2):
            raise ValueError(f'Unexpected CSI shape at raw index {raw_idx}: {raw_csi.shape}')
        csi = raw_csi[..., 0] + 1j * raw_csi[..., 1]
        estimate_rows, peak_tap, peak_share = estimate(csi, geometry['mapping'], correction, wavenumber, bins, taps)
        position = tf_tensor(fields, 'pos-tachy', tf.float64)
        snr = tf_tensor(fields, 'snr', tf.float32)
        gt_age = float(fields['gt-interp-age-tachy'].float_list.value[0])
        distance, true_angle, true_phase, front_cos = reference(position, geometry, wavenumber)
        stride_index = lookup.get(timestamp)
        join = 'matched' if stride_index is not None else ('ambiguous' if timestamp in duplicates else 'not_in_stride5')
        sample = {
            'file_id': file_id, 'file_number': 2, 'raw_index': raw_idx, 'timestamp_s': timestamp,
            'stride5_index': stride_index, 'stride5_join': join,
            'b1_seed10_split': '' if stride_index is None else ('test' if stride_index in charts['b1'][1] else 'train'),
            'p2_seed10_split': '' if stride_index is None else ('test' if stride_index in charts['p2'][1] else 'train'),
            'x_m': float(position[0]), 'y_m': float(position[1]), 'z_m': float(position[2]),
            'tachy_interp_age_s': gt_age,
        }
        samples.append(sample)
        for method, phase, angles, coherence, pairs in estimate_rows:
            for ap, name in enumerate(geometry['names']):
                row = {
                    **sample, 'ap': name, 'method': method,
                    'estimated_projected_deg': angles[ap], 'ref_projected_deg': true_angle[ap],
                    'aoa_error_deg': angles[ap] - true_angle[ap],
                    'phase_deg': np.rad2deg(phase[ap]), 'ref_phase_deg': circ_degrees(true_phase[ap]),
                    'phase_error_deg': circ_degrees(phase[ap] - true_phase[ap]),
                    'phase_coherence': coherence[ap], 'ref_front_cos': front_cos[ap], 'ref_range_m': distance[ap],
                    'median_element_snr_db': np.median(snr[geometry['mapping'][ap]]),
                    'peak_tap_fftshift': peak_tap[ap] if method == 'reftx_peak_tap' else '',
                    'peak_fraction_in_window': peak_share[ap] if method == 'reftx_peak_tap' else '',
                }
                for pair in range(6):
                    row[f'pair_{pair}_phase_deg'] = np.rad2deg(pairs[ap, pair])
                    row[f'pair_{pair}_error_deg'] = circ_degrees(pairs[ap, pair] - true_phase[ap])
                measurements.append(row)
        if len(samples) % 500 == 0:
            print(f'Scanned {count:,} raw records, analyzed {len(samples):,}', flush=True)
    if not samples:
        raise ValueError('Pilot contains no selected records')
    if len(measurements) != len(samples) * len(METHODS) * len(geometry['names']):
        raise RuntimeError('Missing sample/AP/method rows')
    for row in samples + measurements:
        if raw_time_counts[row['timestamp_s']] > 1:
            row.update(stride5_index=None, stride5_join='ambiguous', b1_seed10_split='', p2_seed10_split='')
    for row in measurements:
        row['time_quarter'] = min(4, 1 + 4 * row['raw_index'] // count)
    metrics = summaries(measurements, geometry['names'], config['coherence_threshold'])
    valid_tachy = [row['tachy_interp_age_s'] for row in samples if np.isfinite(row['tachy_interp_age_s'])]
    joined = {status: sum(row['stride5_join'] == status for row in samples)
              for status in ('matched', 'ambiguous', 'not_in_stride5')}
    after = snapshot(tracked_inputs)
    if before != after:
        raise RuntimeError('Input size or modification time changed while the experiment was reading it')
    write_csv(args.out / 'samples.csv', samples)
    write_csv(args.out / 'measurements.csv', measurements)
    write_csv(args.out / 'metrics.csv', metrics)
    metadata = {
        'raw_records': count, 'pilot_samples': len(samples), 'timestamp_span_s': [samples[0]['timestamp_s'], samples[-1]['timestamp_s']],
        'raw_timestamp_duplicate_keys': sum(value > 1 for value in raw_time_counts.values()),
        'stride5_join': joined, 'b1_and_p2_test_indices_identical': charts['b1'][1] == charts['p2'][1],
        'b1_matched_test': sum(row['b1_seed10_split'] == 'test' for row in samples),
        'p2_matched_test': sum(row['p2_seed10_split'] == 'test' for row in samples),
        'versions': {'numpy': np.__version__, 'tensorflow': tf.__version__},
        'carrier_hz': frequency, 'bandwidth_hz': spec['bandwidth'], 'wavelength_m': wavelength,
        'spacing_over_lambda': (geometry['spacing'] / wavelength).tolist(),
        'tachy_interp_age_p95_s': float(np.percentile(valid_tachy, 95)) if valid_tachy else None,
        'geometry': {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in geometry.items()},
        'input_stat_before_and_after': before,
        'sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (spec_path, offsets_path, args.config)},
        'synthetic_sign_and_common_phase_invariance': 'passed',
    }
    (args.out / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ('raw_records', 'pilot_samples', 'timestamp_span_s', 'stride5_join',
                                                 'p2_matched_test', 'b1_and_p2_test_indices_identical')}), flush=True)
    for item in metrics:
        if item['group'] == 'all':
            print(json.dumps(item), flush=True)


if __name__ == '__main__':
    main()
