"""Build paired stride5 input and direction observations from raw CFR."""

from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift, ifft, ifftshift
import tensorflow as tf

sys.path[:0] = [str(Path('../S1_raw_geometry').resolve()), str(Path('../S4_classical_aoa').resolve())]
from estimate_s4 import C, array_inputs, coherence, estimate_cosine, phasor, read_json
from read_s1 import FEATURES


def parse(index, record):
    fields = tf.io.parse_single_example(record, {key: FEATURES[key] for key in ('csi', 'time', 'snr')})
    iq = tf.ensure_shape(tf.io.parse_tensor(fields['csi'], tf.float32), (32, 1024, 2))
    snr = tf.ensure_shape(tf.io.parse_tensor(fields['snr'], tf.float32), (32,))
    return index, fields['time'], tf.complex(iq[..., 0], iq[..., 1]), snr


def directions(field, snr, kd, kc):
    adjacent = field[:, :, :, 1:] * field[:, :, :, :-1].conj()
    h = phasor(adjacent.reshape(-1, 4, 6, field.shape[-1]))
    r_sub, r_pair = coherence(h)
    q, _ = estimate_cosine(h.mean(axis=2, keepdims=True), kd, kc)
    pair_phase = np.angle(h.mean(axis=-1))
    return dict(q_h=q[..., 0], h_r_sub=r_sub, h_r_pair=r_pair, h_quality=r_sub.mean(axis=-1),
                h_phase_pairs=pair_phase, phase_h=np.angle(np.exp(1j * pair_phase).mean(axis=-1)),
                ap_snr=np.median(snr, axis=(-2, -1)))


def taps(field):
    impulse = fftshift(ifft(ifftshift(field, axes=-1), axis=-1), axes=-1)
    return impulse[..., 507:520].reshape(-1, 32, 13)


def samples(raw, file_id, index, count, batch_size):
    table = np.full(count, -1, dtype=np.int64)
    table[index] = np.arange(len(index))
    lut = tf.constant(table)
    data = tf.data.TFRecordDataset(str(raw / f'dichasus-cf{file_id:02d}.tfrecords')).enumerate()
    data = data.filter(lambda i, _: tf.gather(lut, i) >= 0)
    data = data.map(parse, num_parallel_calls=2).batch(batch_size).prefetch(1)
    return table, data.as_numpy_iterator()


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    config = read_json('config.json')
    root = Path(config['output'])
    root.mkdir(exist_ok=True)
    source = Path('../S5A_geometry_loss')
    setup = read_json(source / 'config.json')
    geo_dir = Path('../S1_raw_geometry/run01')
    geometry = read_json(geo_dir / 'geometry.json')
    mapping, spacing, _, _ = array_inputs(geometry, geo_dir / 'adjacent_pairs.csv')
    with np.load(source / 'run01/observations.npz') as data:
        aligned = {k: data[k] for k in data.files}
    with np.load(setup['s3_path']) as data:
        file_counts = np.bincount(data['file_number'])
    count = len(aligned['raw_index'])
    np.testing.assert_array_equal(aligned['stride5_index'], np.arange(16681))
    np.testing.assert_array_equal(aligned['timestamp_s'], np.load(Path(setup['stride5_dir']) / 'timestamps.npy'))
    bins = aligned['signed_bins'] + 512
    k = np.arange(1024)
    angular = (2 * np.pi / 1024 * k).astype(np.float32)
    kd = (2 * np.pi / C * spacing[:, 0, None, None] * aligned['frequency_hz']).astype(np.float32)
    kc = (2 * np.pi / C * spacing[:, 0, None] * geometry['carrier_hz']).astype(np.float32)
    raw = Path(setup['raw_dir'])
    rng = np.random.default_rng(config['perturbation_seed'])
    phase = rng.uniform(-np.pi, np.pi, (count, 4)).astype(np.float32)
    delay = np.empty_like(phase)
    local_toa = np.empty_like(phase)
    features = {s: np.empty((count, 32, 13), np.complex64) for s in ('local', 'async')}
    results = {s: {} for s in features}
    knobs = []
    phase_only_max = 0.
    for file_id in (2, 3, 4):
        dest = np.flatnonzero(aligned['file_number'] == file_id)
        times = aligned['timestamp_s'][dest]
        elapsed = (times - times.min()) / np.ptp(times)
        static = rng.uniform(-config['initial_sto_half_range_samples'], config['initial_sto_half_range_samples'], 4)
        drift = rng.uniform(-config['drift_half_range_samples'], config['drift_half_range_samples'], 4)
        clip = config['jitter_clip_samples']
        jitter = np.clip(rng.normal(0, config['jitter_sd_samples'], (len(dest), 4)), -clip, clip)
        delay[dest] = static + elapsed[:, None] * drift + jitter
        knobs.append(dict(file_number=file_id, initial_samples=static.tolist(), drift_samples=drift.tolist()))
        offsets = read_json(raw / f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo, sto = (np.asarray(offsets[key])[mapping] for key in ('cpo', 'sto'))
        cpo -= cpo[:, :1, :1].copy()
        sto -= sto[:, :1, :1].copy()
        correction = np.exp(1j * (cpo[..., None] + sto[..., None] * angular)).astype(np.complex64)
        table, batches = samples(raw, file_id, aligned['raw_index'][dest], file_counts[file_id], config['batch_size'])
        seen = 0
        for raw_index, stamp, csi, snr in batches:
            ix = dest[table[raw_index]]
            assert (table[raw_index] >= 0).all()
            np.testing.assert_array_equal(stamp, aligned['timestamp_s'][ix])
            local = fftshift(csi[:, mapping], axes=-1) * correction
            # Independently estimate one common timing slope from the eight channels of each AP.
            slope = np.angle(np.sum(local[..., 1:] * local[..., :-1].conj(), axis=(2, 3, 4)))
            local_toa[ix] = -slope * 1024 / (2 * np.pi)
            local *= np.exp(-1j * slope[..., None, None, None] * k.astype(np.float32))
            # This sign translates the circular CIR to later samples for positive delay.
            factor = np.exp(1j * (phase[ix, :, None] - delay[ix, :, None] * angular))
            shifted = local * factor[:, :, None, None, :]
            for state, field in (('local', local), ('async', shifted)):
                features[state][ix] = taps(field)
                values = directions(field[..., bins], snr[:, mapping], kd, kc)
                for key, value in values.items():
                    if key not in results[state]:
                        results[state][key] = np.empty((count, *value.shape[1:]), dtype=value.dtype)
                    results[state][key][ix] = value
            if seen == 0:
                phase_only = local * np.exp(1j * phase[ix, :, None, None, None])
                phase_only_max = max(phase_only_max, float(np.max(np.abs(np.abs(taps(phase_only)) - np.abs(taps(local))))))
            seen += len(ix)
        assert seen == len(dest)
        print(f'cf{file_id:02d}: {seen} paired records', flush=True)
    gates = setup['horizontal_gate']
    for state, values in results.items():
        values['h_pass'] = (values['h_quality'] >= gates[0]) & (values['h_r_pair'] >= gates[1]) & (values['ap_snr'] >= gates[2])
        assert np.isfinite(features[state]).all()
        for key in values:
            assert np.isfinite(values[key]).all()
        np.testing.assert_array_equal(values['h_pass'], aligned['h_pass'])
        path = root / state
        path.mkdir(exist_ok=True)
        np.save(path / 'H.npy', features[state])
        np.savez_compressed(path / 'horizontal.npz', **values)
    checks = dict(
        samples=count, bandwidth_hz=geometry['bandwidth_hz'], references=mapping[:, 0, 0].tolist(),
        injected_clock_parameters=knobs, phase_only_probe_max_tap_amplitude_delta=phase_only_max,
        max_delta_q=float(np.max(np.abs(results['async']['q_h']-results['local']['q_h']))),
        max_delta_q_vs_e2=float(np.max(np.abs(results['async']['q_h']-aligned['q_h']))),
        identical_h_pass=True,
    )
    import json
    (root / 'preparation.json').write_text(json.dumps(checks, indent=2) + '\n')
    np.savez_compressed(root / 'perturbations.npz', phase_rad=phase, delay_samples=delay, local_timing_correction_samples=local_toa,
                        **{k: aligned[k] for k in ('file_number', 'raw_index', 'timestamp_s', 'stride5_index')})
    print(checks, flush=True)


if __name__ == '__main__':
    main()
