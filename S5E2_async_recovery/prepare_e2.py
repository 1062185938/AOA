"""Rebuild paired Local CFR and apply the archived S5-D perturbations."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift
import tensorflow as tf

sys.path.insert(0, str(Path('../S5E1_calibration_ablation').resolve()))
from prepare_e1 import C, array_inputs, cir_metrics, common_sto, directions, load_npz, read_json, samples


def perturb(local, phase, delay, angular):
    phase_factor = np.exp(1j * phase)
    delay_factor = np.exp(-1j * delay[..., None] * angular)
    joint_factor = np.exp(1j * (phase[..., None] - delay[..., None] * angular))
    return (local * phase_factor[..., None, None, None],
            local * delay_factor[..., None, None, :],
            local * joint_factor[..., None, None, :])


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    d = Path(cfg['s5d_dir'])
    root = Path(cfg['output'])
    s5a = Path('../S5A_geometry_loss')
    reference_geo = Path('../S1_raw_geometry/run01')
    geometry = read_json(reference_geo/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geometry, reference_geo/'adjacent_pairs.csv')
    setup = read_json(s5a/'config.json')
    data = load_npz(s5a/'run01/observations.npz')
    split = load_npz(d/'run01/split_indices.npz')
    injection = load_npz(d/'run01/perturbations.npz')
    keys = ('file_number', 'raw_index', 'timestamp_s', 'stride5_index')
    for key in keys:
        np.testing.assert_array_equal(data[key], split[key])
        np.testing.assert_array_equal(data[key], injection[key])
    np.testing.assert_array_equal(data['stride5_index'], np.arange(16681))
    with np.load(setup['s3_path'], allow_pickle=False) as records:
        file_counts = np.bincount(records['file_number'])
    bins = data['signed_bins'] + 512
    np.testing.assert_array_equal(data['signed_bins'], np.r_[np.arange(-64, 0), np.arange(1, 65)])
    kd = (2*np.pi/C*spacing[:, 0, None, None]*data['frequency_hz']).astype(np.float32)
    kc = (2*np.pi/C*spacing[:, 0, None]*geometry['carrier_hz']).astype(np.float32)
    k = np.arange(1024, dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    raw = Path(setup['raw_dir'])
    n = len(split['stride5_index'])
    root.mkdir(exist_ok=True)
    reference_taps = {s: np.load(d/'run01'/name/'H.npy', mmap_mode='r')
                      for s, name in [('R0', 'local'), ('R3', 'async')]}
    reference_dir = {s: load_npz(d/'run01'/name/'horizontal.npz')
                     for s, name in [('R0', 'local'), ('R3', 'async')]}
    taps_out = {s: np.lib.format.open_memmap(root/f'{s}_H.npy', mode='w+', dtype=np.complex64, shape=(n, 32, 13))
                for s in ('R1', 'R2', 'R4')}
    obs = {s: {} for s in cfg['conditions']}
    recovered = np.empty((n, 4), dtype=np.float32)
    counts = {}
    batch_size = read_json(d/'config.json')['batch_size']
    for file_id in (2, 3, 4):
        dest = np.flatnonzero(split['file_number']==file_id)
        offsets = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo, sto = (np.asarray(offsets[key])[mapping] for key in ('cpo', 'sto'))
        cpo -= cpo[:, :1, :1].copy()
        sto -= sto[:, :1, :1].copy()
        correction = np.exp(1j*(cpo[..., None]+sto[..., None]*angular)).astype(np.complex64)
        table, batches = samples(raw, file_id, split['raw_index'][dest], file_counts[file_id], batch_size)
        seen = 0
        for record, stamp, csi, snr in batches:
            ix = dest[table[record]]
            assert (table[record]>=0).all()
            np.testing.assert_array_equal(stamp, split['timestamp_s'][ix])
            relative = fftshift(csi[:, mapping], axes=-1)*correction
            local, slope = common_sto(relative, k)
            np.testing.assert_array_equal(-slope*1024/(2*np.pi), injection['local_timing_correction_samples'][ix])
            phase_only, sto_only, both = perturb(local, injection['phase_rad'][ix], injection['delay_samples'][ix], angular)
            # R4 reads only the perturbed CFR. Ground truth and applied offsets are absent from the estimator.
            restored, remaining_slope = common_sto(both, k)
            recovered[ix] = -remaining_slope*1024/(2*np.pi)
            arranged_snr = snr[:, mapping]
            for condition, field in zip(cfg['conditions'], (local, phase_only, sto_only, both, restored)):
                direction = directions(field[..., bins], arranged_snr, kd, kc)
                taps, cir = cir_metrics(field, 507, 520, 512)
                taps = taps.reshape(-1, 32, 13)
                if condition in reference_taps:
                    np.testing.assert_array_equal(taps, reference_taps[condition][ix])
                    for key in ('q_h', 'phase_h', 'h_r_sub', 'h_r_pair', 'ap_snr'):
                        np.testing.assert_array_equal(direction[key], reference_dir[condition][key][ix])
                else:
                    taps_out[condition][ix] = taps
                for key, result in (direction | cir).items():
                    if key not in obs[condition]:
                        obs[condition][key] = np.empty((n, *result.shape[1:]), dtype=result.dtype)
                    obs[condition][key][ix] = result
            seen += len(ix)
        assert seen == len(dest)
        counts[f'cf{file_id:02d}'] = seen
        print(f'cf{file_id:02d}: {seen:,} paired records, R0 and R3 match S5-D exactly', flush=True)
    for data_memmap in taps_out.values():
        data_memmap.flush()
    gates = setup['horizontal_gate']
    assert gates == [0.9, 0.8, 10]
    for condition, values in obs.items():
        assert all(np.isfinite(x).all() for x in values.values())
        values['h_pass'] = ((values['h_quality']>=gates[0]) & (values['h_r_pair']>=gates[1]) &
                            (values['ap_snr']>=gates[2]))
        np.testing.assert_array_equal(values['h_pass'], reference_dir['R0']['h_pass'])
        np.testing.assert_allclose(values['full_energy'], obs['R0']['full_energy'], atol=0, rtol=1e-6)
    values = {key: np.stack([x[key] for x in obs.values()]) for key in obs['R0']}
    np.savez_compressed(root/'recovery_observations.npz', conditions=list(obs), **values,
                        **{k: split[k] for k in (*keys, 'train', 'validation', 'test', 'original_train')},
                        signed_bins=data['signed_bins'], frequency_hz=data['frequency_hz'],
                        r4_estimated_sto_samples=recovered,
                        injection_phase_rad=injection['phase_rad'], injection_sto_samples=injection['delay_samples'])
    np.savez_compressed(root/'split_indices.npz', **split)
    verification = dict(records=n, files=counts, archived_reference_taps_and_direction_bitwise_match=['R0', 'R3'],
                        same_q1_mask_all_conditions=True, recovered_from='R3 AP-local eight-channel CFR',
                        tap_window=[507, 520], bandwidth_hz=geometry['bandwidth_hz'])
    (root/'preparation.json').write_text(json.dumps(verification, indent=2)+'\n', encoding='utf-8')
    print(verification, flush=True)


if __name__=='__main__':
    main()
