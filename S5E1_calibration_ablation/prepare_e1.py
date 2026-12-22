"""Stream stride5 raw CSI once and measure the four calibration conditions."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift, ifft, ifftshift
import tensorflow as tf

sys.path.insert(0, str(Path('../S5D_ap_async').resolve()))
from prepare_async import C, array_inputs, directions, read_json, samples


def common_sto(field, k):
    slope = np.angle(np.sum(field[..., 1:] * field[..., :-1].conj(), axis=(2, 3, 4)))
    corrected = field * np.exp(-1j * slope[..., None, None, None] * k)
    return corrected, slope


def cir_metrics(field, begin, end, zero):
    cir = fftshift(ifft(ifftshift(field, axes=-1), axis=-1), axes=-1)
    energy = np.sum(np.abs(cir)**2, axis=(2, 3))
    peak = np.argmax(energy, axis=-1)
    full_energy = energy.sum(axis=-1)
    taps = np.ascontiguousarray(cir[..., begin:end], dtype=np.complex64)
    pow_db = 20 * np.log10(np.linalg.norm(taps.reshape(len(taps), 4, -1), axis=-1))
    return taps, dict(peak_offset_samples=peak.astype(np.int16)-zero,
                      peak_in_window=(peak>=begin)&(peak<end),
                      energy_retention=energy[..., begin:end].sum(axis=-1)/full_energy,
                      full_energy=full_energy, ap_power_db=pow_db)


def load_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    source = Path(cfg['s5d_dir'])
    root = Path(cfg['output'])
    setup = read_json(Path(cfg['s5a_dir'])/'config.json')
    geo_dir = Path(cfg['s1_dir'])
    geometry = read_json(geo_dir/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geometry, geo_dir/'adjacent_pairs.csv')
    split = load_npz(source/'run01/split_indices.npz')
    aligned = load_npz(Path(cfg['s5a_dir'])/'run01/observations.npz')
    key_names = ('file_number', 'raw_index', 'timestamp_s', 'stride5_index')
    for key in key_names:
        np.testing.assert_array_equal(aligned[key], split[key])
    np.testing.assert_array_equal(split['stride5_index'], np.arange(16681))
    np.testing.assert_array_equal(split['timestamp_s'], np.load(Path(setup['stride5_dir'])/'timestamps.npy'))
    with np.load(setup['s3_path']) as data:
        file_counts = np.bincount(data['file_number'])
    count = len(split['raw_index'])
    k = np.arange(1024, dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    bins = aligned['signed_bins']+512
    np.testing.assert_array_equal(aligned['signed_bins'], np.r_[np.arange(-64, 0), np.arange(1, 65)])
    kd = (2*np.pi/C*spacing[:, 0, None, None]*aligned['frequency_hz']).astype(np.float32)
    kc = (2*np.pi/C*spacing[:, 0, None]*geometry['carrier_hz']).astype(np.float32)
    raw = Path(setup['raw_dir'])
    gates = setup['horizontal_gate']
    assert gates == [0.9, 0.8, 10]
    window = cfg['tap_window']
    assert window == [507, 520]
    local = np.load(source/'run01/local/H.npy', mmap_mode='r')
    local_dir = load_npz(source/'run01/local/horizontal.npz')
    batch_size = read_json(source/'config.json')['batch_size']
    storage = {label: {} for label in cfg['conditions']}
    scans = {}
    root.mkdir(exist_ok=True)
    for file_id in (2, 3, 4):
        dest = np.flatnonzero(split['file_number']==file_id)
        offsets = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo, sto = (np.asarray(offsets[key])[mapping] for key in ('cpo', 'sto'))
        cpo -= cpo[:, :1, :1].copy()
        sto -= sto[:, :1, :1].copy()
        multiplier = np.exp(1j*(cpo[..., None]+sto[..., None]*angular)).astype(np.complex64)
        table, batches = samples(raw, file_id, split['raw_index'][dest], file_counts[file_id], batch_size)
        seen = 0
        for raw_index, stamp, csi, snr in batches:
            ix = dest[table[raw_index]]
            assert (table[raw_index]>=0).all()
            np.testing.assert_array_equal(stamp, split['timestamp_s'][ix])
            raw_cfr = fftshift(csi[:, mapping], axes=-1)
            relative = raw_cfr*multiplier
            common, slope_raw = common_sto(raw_cfr, k)
            combined, slope_relative = common_sto(relative, k)
            values_by_condition = dict(C0=(raw_cfr, None), C1=(common, slope_raw),
                                       C2=(relative, None), C3=(combined, slope_relative))
            for label, (field, slope) in values_by_condition.items():
                measured = directions(field[..., bins], snr[:, mapping], kd, kc)
                taps, cir = cir_metrics(field, *window, cfg['ifft_zero_index'])
                measured.update(cir)
                measured['common_sto_samples'] = np.zeros((len(ix), 4), np.float32) if slope is None else -slope*1024/(2*np.pi)
                if label=='C3':
                    np.testing.assert_array_equal(taps.reshape(-1, 32, 13), local[ix])
                    for key in ('q_h', 'phase_h', 'h_r_sub', 'h_r_pair', 'ap_snr'):
                        np.testing.assert_array_equal(measured[key], local_dir[key][ix])
                for key, data in measured.items():
                    if key not in storage[label]:
                        storage[label][key] = np.empty((count, *data.shape[1:]), dtype=data.dtype)
                    storage[label][key][ix] = data
            seen += len(ix)
        assert seen == len(dest)
        scans[f'cf{file_id:02d}'] = seen
        print(f'cf{file_id:02d}: {seen:,} records in all four conditions; C3 equals Local', flush=True)
    for label, values in storage.items():
        assert all(np.isfinite(x).all() for x in values.values())
        values['h_pass'] = ((values['h_quality']>=gates[0]) & (values['h_r_pair']>=gates[1]) &
                            (values['ap_snr']>=gates[2]))
        np.testing.assert_allclose(values['full_energy'], storage['C0']['full_energy'], rtol=1e-6, atol=0)
        assert ((values['energy_retention']>=0)&(values['energy_retention']<=1)).all()
    np.testing.assert_array_equal(storage['C3']['h_pass'], local_dir['h_pass'])
    delta = {}
    for a, b in (('C0', 'C1'), ('C2', 'C3')):
        first, second = storage[a], storage[b]
        np.testing.assert_array_equal(first['h_pass'], second['h_pass'])
        diff = float(np.max(np.abs(first['q_h']-second['q_h'])))
        assert diff<1e-5
        delta[f'{a}_to_{b}'] = diff
    fields = {key: np.stack([values[key] for values in storage.values()]) for key in storage['C0']}
    np.savez_compressed(root/'calibration_observations.npz', conditions=list(storage), **fields,
                        **{k: split[k] for k in key_names}, train=split['train'], validation=split['validation'],
                        original_train=split['original_train'], test=split['test'],
                        signed_bins=aligned['signed_bins'], frequency_hz=aligned['frequency_hz'])
    verification = dict(records=count, by_file=scans, references=mapping[:, 0, 0].tolist(), tap_window=window,
                        bandwidth_hz=geometry['bandwidth_hz'], c3_taps_and_directions_bitwise_equal_s5d_local=True,
                        common_sto_preserves_q1_mask=True, common_sto_max_q_delta=delta, input_alignment_exact=True)
    (root/'verification.json').write_text(json.dumps(verification, indent=2)+'\n', encoding='utf-8')
    print(verification, flush=True)


if __name__=='__main__':
    main()
