"""Assemble paired synthetic conditions from AP-local S6-C waveforms and fit CSI gates."""

import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'S5B_joint_training'
S6C = HERE.parent / 'S6C_snr_robustness' / 'run01'
S7A = HERE.parent / 'S7A_low_snr_direction_recovery' / 'run01'
S7B1 = HERE.parent / 'S7B1_direction_recovery_training' / 'run01'
sys.path.insert(0, str(S7B1.parent))
from evaluate_s7b1 import read_json, write_json, csv_write


KEYS = ('stride5_index', 'timestamp_s', 'raw_index', 'file_number',
        'train', 'validation', 'test', 'original_train')


def read_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def qtile(values, q):
    return float(np.quantile(values, q, method='higher'))


def blind_policies(sub, pair, train, cfg, s7a_options):
    """One shared calibration. No noise assignments are passed to this function."""
    score = sub*pair
    context = np.median(sub, axis=-1)
    borders = [qtile(context[:, train], q) for q in cfg['context_quantiles']]
    bins = np.digitize(context, borders)
    candidates = {}
    params = {}

    def record(name, family, mask, **settings):
        candidates[name] = mask
        params[name] = dict(family=family, **settings)

    record('D2-U2', 'D2-U2', (sub >= .9) & (pair >= .8), R_sub=.9, R_pair=.8)
    for name, (a, b) in s7a_options.items():
        record(name, 'Uniform', (sub >= a) & (pair >= b), R_sub=a, R_pair=b)
    top = qtile(score[:, train], .5)
    record('Top50', 'Top50', score >= top, global_score_cutoff=top)
    for retained in cfg['retention']:
        fit_score = score[:, train]
        fit_bins = bins[:, train]
        conditional = [qtile(fit_score[fit_bins == i], 1-retained) for i in range(len(borders)+1)]
        mask = score >= np.array(conditional)[bins, None].astype(score.dtype)
        adapt = f'A{retained:.0%}'
        record(adapt, 'Adaptive', mask, retention=retained, context_boundaries=borders,
               conditional_score_cutoffs=conditional)
        for floor in cfg['floor_quantiles']:
            minimum = qtile(fit_score, floor)
            record(f'{adapt}-F{floor:.0%}', 'Adaptive-Floor', mask & (score >= minimum),
                   retention=retained, floor_quantile=floor, global_score_floor=minimum,
                   context_boundaries=borders, conditional_score_cutoffs=conditional)
    return candidates, params, bins


def main():
    cfg = read_json(HERE/'config.json')
    root = HERE/cfg['output']
    inputs = root/'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    s6 = read_npz(S6C/'inputs/direction_observations.npz')
    s7 = read_npz(S7A/'direction_observations.npz')
    ordered = [list(s6['conditions']).index(c) for c in cfg['levels']]
    old = read_npz(S7B1/'split_indices.npz')
    for k in KEYS:
        np.testing.assert_array_equal(s6[k], s7[k])
        np.testing.assert_array_equal(s6[k], old[k])
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not np.intersect1d(s6[a],s6[b]).size
    fields = ('q_h','mean_r_sub','r_pair','u2')
    for level, ci in zip(cfg['levels'], ordered):
        j = list(s7['conditions']).index(level)
        for k in fields:
            np.testing.assert_array_equal(s6[k][ci], s7[k][j])
    n = len(s6['stride5_index'])
    assert n == 16681
    rng = np.random.default_rng(cfg['schedule_seed'])
    k = len(cfg['levels'])
    packet = np.broadcast_to(rng.integers(k, size=(n,1), dtype=np.int8), (n,4))
    per_ap = rng.integers(k, size=(n,4),dtype=np.int8)
    assigned = np.stack([packet, per_ap])
    same = assigned == assigned[:, :, :1]
    assert same[0].all() and same[1].all(axis=1).mean() < .02
    rec = np.arange(n)[:, None]
    ap = np.arange(4)[None, :]
    obs = {key:s6[key][ordered][assigned, rec, ap] for key in fields}
    np.savez_compressed(inputs/'direction_observations.npz', states=cfg['conditions'], **obs,
                        **{key:s6[key] for key in KEYS})
    np.savez_compressed(inputs/'reference_noise_assignments.npz',
                        levels=cfg['levels'], states=cfg['conditions'], level_index=assigned)
    previous = read_json(S6C/'preparation.json')['feature_paths']
    h = [np.load(previous[state], mmap_mode='r').reshape(n,4,8,13) for state in cfg['levels']]
    assert all(x.shape==(n,4,8,13) and x.dtype==np.complex64 for x in h)
    for state, ids in zip(cfg['conditions'], assigned):
        expanded = np.empty((n,4,8,13), dtype=np.complex64)
        for index, x in enumerate(h):
            mask = ids == index
            expanded[mask] = x[mask]
            np.testing.assert_array_equal(expanded[mask], x[mask])
        np.save(inputs/f'{state}_H.npy', expanded.reshape(n,32,13))
    cutoffs = read_json(S7A/'train_cutoffs.json')['lower_levels']
    fixed_options = dict(Uniform_L25=cutoffs['L25'], Uniform_L50=cutoffs['L50'],
                         Uniform_L25_L50=[cutoffs['L25'][0], cutoffs['L50'][1]])
    sub, pair = obs['mean_r_sub'], obs['r_pair']
    policies, params, context = blind_policies(sub, pair, s6['train'], cfg, fixed_options)
    np.testing.assert_array_equal(policies['D2-U2'], obs['u2'])
    selected = read_json(S7A/'locked_plan.json')
    lookup = [selected[s] for s in cfg['levels']]
    oracle_thresholds = np.array([[r['cutoff_a'],r['cutoff_b']] for r in lookup],dtype=np.float32)
    threshold = oracle_thresholds[assigned]
    policies['S7A-SNR-Ref'] = (sub >= threshold[..., 0]) & (pair >= threshold[..., 1])
    params['S7A-SNR-Ref'] = dict(family='S7A-SNR-Ref',
                                mapping=dict(zip(cfg['levels'], oracle_thresholds.tolist())))
    np.savez_compressed(root/'masks.npz', states=cfg['conditions'], candidates=list(policies),
                        masks=np.stack(list(policies.values()),axis=1), context_bin=context)
    write_json(root/'candidate_parameters.json', params)
    cells = []
    for j, state in enumerate(cfg['conditions']):
        for split in ('train','validation','test'):
            for i, level in enumerate(cfg['levels']):
                frequency = (assigned[j,s6[split]]==i).mean(axis=0)
                cells.append(dict(state=state, split=split, noise_level=level,
                                  **{f'AP{a}_share':float(frequency[a]) for a in range(4)}))
    csv_write(root/'noise_schedule_summary.csv', cells)
    write_json(root/'input_audit.json', dict(rows=n, exact_historical_csi_source=True, target='S6-C M2',
               s6c_original_indices_match=True, s7a_angles_and_quality_match=True, calibration_pool_records=len(s6['train']),
               split_disjoint=True, uses_snr_only=['S7A-SNR-Ref'], waveforms_reused_from=previous,
               schedule_sha256=hashlib.sha256(assigned.tobytes()).hexdigest(), schedule_seed=cfg['schedule_seed'],
               independent_ap_noise_levels=True, same_waveform_if_same_packet_ap_level=True))
    print('Verified both schedules, AP-local CIR, exact M2 targets, and shared train-only CSI calibration', flush=True)


if __name__=='__main__':
    main()
