"""Get CSI-only quality and direction observations under controlled AWGN."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift, ifft, ifftshift
import tensorflow as tf

sys.path.insert(0, str(Path('../S5E1_calibration_ablation').resolve()))
from prepare_e1 import C, array_inputs, common_sto, load_npz, read_json, samples
from estimate_s4 import coherence, estimate_cosine, phasor


def phase_fit(h, freq_mhz):
    """Fit unwrapped phase on the actual frequency grid, then score circular residuals."""
    y = np.unwrap(np.angle(h), axis=-1)
    center = y.mean(axis=-1)
    slope = np.sum(y*freq_mhz, axis=-1)/np.sum(freq_mhz**2)
    errors = y-center[..., None]-slope[..., None]*freq_mhz
    wrapped = (errors+np.pi)%(2*np.pi)-np.pi
    return dict(fit_residual_deg=np.degrees(np.sqrt(np.mean(wrapped**2, axis=-1))),
                fit_unwrapped_residual_deg=np.degrees(np.sqrt(np.mean(errors**2, axis=-1))),
                fit_slope_rad_mhz=slope,
                fit_detrended_r=np.abs(np.mean(np.exp(1j*wrapped), axis=-1)))


def angles(q):
    return np.degrees(np.arcsin(np.clip(q, -1, 1)))


def horizontal(field, snr, original_snr, kd, kc, freq_mhz):
    same_bin = field[:, :, :, 1:]*field[:, :, :, :-1].conj()
    h = phasor(same_bin.reshape(len(field), 4, 6, len(freq_mhz)))
    r_sub, r_pair = coherence(h)
    equal = h.mean(axis=2, keepdims=True)
    q_ap, _ = estimate_cosine(equal, kd, kc)
    leave_one_out = (h.sum(axis=2, keepdims=True)-h)/5
    q, _ = estimate_cosine(np.concatenate((h, leave_one_out), axis=2), kd, kc)
    q_pair, q_other = np.split(q, 2, axis=2)
    phase = np.angle(h.mean(axis=-1))
    pair_snr = np.minimum(snr[..., 1:], snr[..., :-1]).reshape(len(field), 4, 6)
    pair = phase_fit(h, freq_mhz)
    pair.update(q_h=q_pair, q_loo_h=q_other, disagreement_deg=np.abs(angles(q_pair)-angles(q_other)),
                phase_h=phase, r_sub=r_sub, snr_db=pair_snr)
    ap = dict(q_h=q_ap[..., 0], phase_h=np.angle(np.exp(1j*phase).mean(axis=2)),
              mean_r_sub=r_sub.mean(axis=2), r_pair=r_pair, snr_db=np.median(snr, axis=(2, 3)),
              original_snr_db=np.median(original_snr, axis=(2, 3)),
              disagreement_deg=np.median(pair['disagreement_deg'], axis=2),
              fit_residual_deg=np.median(pair['fit_residual_deg'], axis=2),
              fit_unwrapped_residual_deg=np.median(pair['fit_unwrapped_residual_deg'], axis=2),
              abs_fit_slope_rad_mhz=np.median(np.abs(pair['fit_slope_rad_mhz']), axis=2),
              fit_detrended_r=np.median(pair['fit_detrended_r'], axis=2))
    return pair, ap


def power_and_spread(power, times_ns):
    total = power.sum(axis=-1)
    first = np.sum(power*times_ns, axis=-1)/total
    rms = np.sqrt(np.sum(power*(times_ns-first[..., None])**2, axis=-1)/total)
    return 10*np.log10(total), rms


def delays(field, window, sample_ns):
    cir = fftshift(ifft(ifftshift(field, axes=-1), axis=-1), axes=-1)
    begin, end = window
    full_power = np.square(np.abs(cir))
    tap_power = full_power[..., begin:end]
    delay_axis = (np.arange(begin, end)-512)*sample_ns
    pair_power = (tap_power[..., 1:, :]+tap_power[..., :-1, :]).reshape(len(field), 4, 6, end-begin)
    ap_power = tap_power.sum(axis=(2, 3))
    pair_db, pair_rms = power_and_spread(pair_power, delay_axis)
    ap_db, ap_rms = power_and_spread(ap_power, delay_axis)
    retention = ap_power.sum(axis=-1)/full_power.sum(axis=(2, 3, 4))
    return (dict(power_db=pair_db, delay_spread_ns=pair_rms),
            dict(power_db=ap_db, delay_spread_ns=ap_rms, energy_retention=retention),
            np.asarray(cir[..., begin:end], dtype=np.complex64).reshape(len(field), 32, end-begin))


def verify_fit(freq):
    slope = .27
    field = np.exp(1j*(2.96+slope*freq))
    data = phase_fit(field, freq)
    np.testing.assert_allclose(data['fit_slope_rad_mhz'], slope, atol=2e-7)
    np.testing.assert_allclose(data['fit_residual_deg'], 0, atol=1e-5)


def fill(storage, condition, scope, ix, fields, n):
    for key, value in fields.items():
        full_key = f'{scope}_{key}'
        if full_key not in storage[condition]:
            dtype = value.dtype if value.dtype==bool else np.float32
            storage[condition][full_key] = np.empty((n, *value.shape[1:]), dtype=dtype)
        storage[condition][full_key][ix] = value


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    s5d = Path(cfg['s5d_dir'])
    s5a = Path(cfg['s5a_dir'])
    geo_dir = Path(cfg['s1_dir'])
    geometry = read_json(geo_dir/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geometry, geo_dir/'adjacent_pairs.csv')
    setup = read_json(s5a/'config.json')
    aligned = load_npz(s5a/'run01/observations.npz')
    split = load_npz(s5d/'run01/split_indices.npz')
    archived = load_npz(s5d/'run01/local/horizontal.npz')
    archived_taps = np.load(s5d/'run01/local/H.npy', mmap_mode='r')
    with np.load(setup['s3_path'], allow_pickle=False) as data:
        file_counts = np.bincount(data['file_number'])
    records = ('file_number', 'raw_index', 'timestamp_s', 'stride5_index')
    for key in records:
        np.testing.assert_array_equal(aligned[key], split[key])
    n = len(split['stride5_index'])
    np.testing.assert_array_equal(split['stride5_index'], np.arange(16681))
    np.testing.assert_array_equal(aligned['signed_bins'], np.r_[np.arange(-64, 0), np.arange(1, 65)])
    bins = aligned['signed_bins']+512
    frequency = aligned['frequency_hz']
    freq_mhz = (frequency-frequency.mean())/1e6
    verify_fit(freq_mhz)
    kd = (2*np.pi/C*spacing[:, 0, None, None]*frequency).astype(np.float32)
    kc = (2*np.pi/C*spacing[:, 0, None]*geometry['carrier_hz']).astype(np.float32)
    k = np.arange(1024, dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    sample_ns = 1e9/geometry['bandwidth_hz']
    raw = Path(setup['raw_dir'])
    rng = np.random.default_rng(cfg['noise_seed'])
    root = Path(cfg['output'])
    root.mkdir(exist_ok=True)
    assert cfg['q1_thresholds']==setup['horizontal_gate'] and cfg['tap_window']==[507, 520]
    gsub, gpair, gsnr = cfg['q1_thresholds']
    storage = {c: {} for c in cfg['noise_conditions']}
    scans = {}
    batch_size = read_json(s5d/'config.json')['batch_size']
    for file_id in (2, 3, 4):
        dest = np.flatnonzero(split['file_number']==file_id)
        offsets = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo, sto = (np.asarray(offsets[key])[mapping] for key in ('cpo', 'sto'))
        cpo -= cpo[:, :1, :1].copy()
        sto -= sto[:, :1, :1].copy()
        multiplier = np.exp(1j*(cpo[..., None]+sto[..., None]*angular)).astype(np.complex64)
        table, batches = samples(raw, file_id, split['raw_index'][dest], file_counts[file_id], batch_size)
        seen = 0
        for record, stamp, csi, snr in batches:
            ix = dest[table[record]]
            assert (table[record]>=0).all()
            np.testing.assert_array_equal(stamp, split['timestamp_s'][ix])
            raw_cfr = fftshift(csi[:, mapping], axes=-1)
            original_snr = snr[:, mapping]
            chan_power = np.mean(np.abs(raw_cfr[..., bins])**2, axis=-1)
            ap_power = chan_power.mean(axis=(2, 3))
            native_snr = np.power(10., original_snr/10.)
            native_noise = chan_power/(1+native_snr)
            signal = chan_power-native_noise
            random = rng.standard_normal((*raw_cfr.shape, 2), dtype=np.float32)
            unit_noise = (random[..., 0]+1j*random[..., 1])*np.float32(2**-.5)
            realized = np.mean(np.abs(unit_noise[..., bins])**2, axis=(2, 3, 4))
            for condition, snr_db in cfg['noise_conditions'].items():
                if snr_db is None:
                    sample = raw_cfr
                    channel_snr = original_snr
                    variance = np.zeros_like(ap_power)
                else:
                    variance = ap_power*np.float32(10**(-snr_db/10))
                    sample = raw_cfr+unit_noise*np.sqrt(variance)[..., None, None, None]
                    channel_snr = 10*np.log10(signal/(native_noise+variance[..., None, None]))
                cfr, _ = common_sto(sample*multiplier, k)
                pair, ap = horizontal(cfr[..., bins], channel_snr, original_snr, kd, kc, freq_mhz)
                pair_delay, ap_delay, taps = delays(cfr, cfg['tap_window'], sample_ns)
                pair.update(pair_delay)
                ap.update(ap_delay)
                ap.update(injected_variance=variance, realized_unit_noise_power=realized)
                coherent = (ap['mean_r_sub']>=gsub)&(ap['r_pair']>=gpair)
                ap['q1'] = coherent&(ap['snr_db']>=gsnr)
                ap['q1_original_snr'] = coherent&(ap['original_snr_db']>=gsnr)
                if snr_db is None:
                    np.testing.assert_array_equal(taps, archived_taps[ix])
                    for value, key in [('q_h','q_h'), ('phase_h','phase_h'), ('mean_r_sub','h_quality'),
                                       ('r_pair','h_r_pair'), ('q1','h_pass')]:
                        np.testing.assert_array_equal(ap[value], archived[key][ix])
                    np.testing.assert_array_equal(pair['phase_h'], archived['h_phase_pairs'][ix])
                fill(storage, condition, 'pair', ix, pair, n)
                fill(storage, condition, 'ap', ix, ap, n)
            seen+=len(ix)
        assert seen==len(dest)
        scans[f'cf{file_id:02d}']=seen
        print(f'cf{file_id:02d}: {seen:,} records in five conditions, measured Local matches archive', flush=True)
    assert all(np.isfinite(a).all() for s in storage.values() for a in s.values())
    stats = {key: np.stack([s[key] for s in storage.values()]) for key in storage['measured']}
    np.savez_compressed(root/'quality_observations.npz', **stats, conditions=list(storage), signed_bins=aligned['signed_bins'],
                        frequency_hz=frequency, **{key:split[key] for key in (*records, 'train','validation','test','original_train')})
    metadata = dict(records=n, file_counts=scans, clean_local_taps_direction_gate_bitwise_match=True,
                    frequency_bins=len(bins), original_split_exact=True, band_reference='AP mean over 8 channels and 128 bins',
                    injected_conditions=cfg['noise_conditions'], noise_seed=cfg['noise_seed'],
                    complex_variance_convention='equal real and imaginary variance; shared realization across strengths only',
                    average_unit_noise_power=float(stats['ap_realized_unit_noise_power'][0].mean()),
                    window=cfg['tap_window'], sample_ns=sample_ns)
    (root/'preparation.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(metadata, flush=True)


if __name__=='__main__':
    main()
