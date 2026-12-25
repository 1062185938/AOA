"""Evaluate five input conditions using the original, frozen S5-D Local models."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

BASE = Path('../S5B_joint_training').resolve()
sys.path.insert(0, str(BASE))
from train_s5b import FeatureExtractor, inference, load_model, read_json, read_npz, write_csv, write_json
from evaluate_s5b import position_scores


def orientation(xy, truth):
    a = xy.astype(np.float64)
    b = truth.astype(np.float64)
    cov = (a-a.mean(axis=0)).T @ (b-b.mean(axis=0))
    singular = np.linalg.svd(cov, compute_uv=False)
    if singular[0] <= 0 or singular[1]/singular[0] <= 1e-8:
        return 'undefined'
    return 'reflected' if np.linalg.det(cov)<0 else 'same'


def feature_differences(path, taps, x, obs, truth):
    names = obs['conditions']
    raw_reference = np.abs(taps[0]).reshape(len(taps[0]), -1)
    reference_norm = np.linalg.norm(raw_reference, axis=1)
    x_reference = x[0].numpy()
    r0_power = obs['ap_power_db'][0]
    rows, per_record = [], {'raw_amplitude_relative_l2': [], 'normalized_feature_mae': [], 'normalized_feature_l2': []}
    geo = read_json('../S1_raw_geometry/run01/geometry.json')
    centers = np.array([v['center_m'] for v in geo['aps']])
    axes = np.array([v['right'] for v in geo['aps']])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    direction = truth[:, None]-centers
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    truth_q = np.einsum('nad,ad->na', direction, axes).clip(-1, 1)
    q1 = obs['h_pass'][0]
    test_ix = obs['test']
    offline_sto_error = obs['r4_estimated_sto_samples']-obs['injection_sto_samples']
    for i, label in enumerate(names):
        raw = np.abs(taps[i]).reshape(len(taps[i]), -1)
        delta = x[i].numpy()-x_reference
        raw_change = np.linalg.norm(raw-raw_reference, axis=1)/reference_norm
        mae = np.abs(delta).mean(axis=1)
        l2 = np.linalg.norm(delta, axis=1)
        per_record['raw_amplitude_relative_l2'].append(raw_change)
        per_record['normalized_feature_mae'].append(mae)
        per_record['normalized_feature_l2'].append(l2)
        q = obs['q_h'][i]
        angle_error = np.degrees(np.abs(np.arcsin(np.clip(q, -1, 1))-np.arcsin(truth_q)))
        dq = np.abs(q-obs['q_h'][0])
        dp = np.degrees(np.abs(np.angle(np.exp(1j*(obs['phase_h'][i]-obs['phase_h'][0])))))
        power = obs['ap_power_db'][i]
        for split, ids in [('all', slice(None)), ('test', test_ix)]:
            errors = angle_error[ids][q1[ids]]
            rows.append(dict(condition=str(label), split=split, samples=len(q[ids]),
                             q_max_delta=float(dq[ids].max()), phase_max_delta_deg=float(dp[ids].max()),
                             projection_mae_all_deg=float(angle_error[ids].mean()),
                             projection_mae_q1_deg=float(errors.mean()),
                             projection_p95_q1_deg=float(np.percentile(errors, 95)),
                             q1_coverage=float(q1[ids].mean()),
                             raw_amplitude_relative_l2_mean=float(raw_change[ids].mean()),
                             normalized_feature_mae=float(mae[ids].mean()),
                             normalized_feature_l2_mean=float(l2[ids].mean()),
                             normalized_feature_l2_p95=float(np.percentile(l2[ids], 95)),
                             peak_in_window=float(obs['peak_in_window'][i, ids].mean()),
                             cir_retention=float(obs['energy_retention'][i, ids].mean()),
                             ap_power_mae_db=float(np.abs(power[ids]-r0_power[ids]).mean()),
                             strongest_ap_change=float((power[ids].argmax(axis=1)!=r0_power[ids].argmax(axis=1)).mean()),
                             r4_sto_error_mae_samples=float(np.abs(offline_sto_error[ids]).mean()) if label=='R4' else None,
                             r4_sto_error_max_samples=float(np.abs(offline_sto_error[ids]).max()) if label=='R4' else None))
    np.savez_compressed(path/'per_record_feature_changes.npz', conditions=names, stride5_index=obs['stride5_index'],
                        **{key: np.stack(value) for key,value in per_record.items()})
    write_csv(path/'feature_direction_summary.csv', rows)
    return rows


def evaluate(path, source, cfg, models, seeds, names, x, ids, truth):
    if not torch.cuda.is_available():
        raise RuntimeError('Original S5-D predictions use CUDA inference.')
    ref_dir = Path(cfg['data_dir'])
    ap = np.load(ref_dir/'AP_pos.npy')[:, :2].astype(np.float32)
    runtime = SimpleNamespace(cfg=cfg, ap=ap, device=torch.device('cuda:0'))
    xy_store = np.empty((len(models), len(seeds), len(names), len(ids), 2), np.float32)
    scores, replay = [], []
    for mi, method in enumerate(models):
        for si, seed in enumerate(seeds):
            model_dir = source/'run01/local/formal'/method/f'seed{seed}'
            status = read_json(model_dir/'train_status.json')
            assert status['seed']==seed and status['epochs_completed']==100 and not status['nonfinite']
            model = load_model(runtime, model_dir)
            for ci, condition in enumerate(names):
                runtime.x_cpu = x[ci]
                if condition in ('R0', 'R3'):
                    archive = (model_dir if condition=='R0' else
                               source/'run01/frozen/local_to_async'/method/f'seed{seed}')
                    pred = read_npz(archive/'prediction.npz')
                    np.testing.assert_array_equal(pred['index'], ids)
                    xy = pred['xy']
                    if si==0:
                        checked = inference(runtime, model, ids)
                        np.testing.assert_array_equal(checked, xy)
                        replay.append(dict(method=method, seed=seed, condition=str(condition), bitwise_match=True))
                else:
                    xy = inference(runtime, model, ids)
                assert xy.shape==(len(ids), 2) and np.isfinite(xy).all()
                xy_store[mi, si, ci] = xy
                error = np.linalg.norm(xy-truth, axis=1)
                scores.append(dict(method=method, seed=seed, condition=str(condition), **position_scores(error),
                                   orientation=orientation(xy, truth),
                                   source='archived_S5D' if condition in ('R0', 'R3') else 'frozen_inference'))
        print(f'{method}: saved five conditions for all {len(seeds)} frozen models', flush=True)
    np.savez_compressed(path/'predictions.npz', methods=models, seeds=seeds, conditions=names, stride5_index=ids,
                        true_xy=truth, ap_xy=ap, xy=xy_store, error_m=np.linalg.norm(xy_store-truth, axis=-1))
    write_csv(path/'per_seed_scores.csv', scores)
    write_json(path/'replay_verification.json', dict(archive_replays=replay, reused_predictions=40,
                                                    new_forward_pass_predictions=60, models_trained=0))
    return scores


def summarize(root, scores, names, methods, seeds):
    by = {(r['method'], r['condition'], r['seed']): r for r in scores}
    rows, pairs = [], []
    for method in methods:
        for condition in names:
            obs = [by[method, condition, s] for s in seeds]
            metrics = {}
            for metric in ('MDE', 'P95', 'RMSE', 'median_m'):
                v = [o[metric] for o in obs]
                metrics.update({metric+'_mean': float(np.mean(v)), metric+'_sd': float(np.std(v, ddof=1))})
            rows.append(dict(method=method, condition=str(condition), seeds=len(seeds), **metrics,
                             mirror_count=sum(o['orientation']=='reflected' for o in obs),
                             orientation_count=sum(o['orientation']!='undefined' for o in obs)))
            for item in obs:
                seed = item['seed']
                base = by[method, 'R0', seed]
                async_item = by[method, 'R3', seed]
                pairs.append(dict(method=method, condition=str(condition), seed=seed,
                                  MDE_delta_from_R0_m=item['MDE']-base['MDE'],
                                  P95_delta_from_R0_m=item['P95']-base['P95'],
                                  MDE_delta_from_R3_m=item['MDE']-async_item['MDE'],
                                  P95_delta_from_R3_m=item['P95']-async_item['P95'],
                                  orientation_R0=base['orientation'], orientation_R3=async_item['orientation'],
                                  orientation_this=item['orientation']))
    write_csv(root/'summary.csv', rows)
    write_csv(root/'paired_deltas.csv', pairs)
    return rows, pairs


def main():
    design = read_json('config.json')
    root = Path(design['output'])
    source = Path(design['s5d_dir'])
    prep = read_json(root/'preparation.json')
    assert prep['archived_reference_taps_and_direction_bitwise_match']==['R0','R3']
    obs = read_npz(root/'recovery_observations.npz')
    split = read_npz(source/'run01/split_indices.npz')
    for key in ('file_number', 'raw_index', 'timestamp_s', 'stride5_index', 'train', 'test', 'validation', 'original_train'):
        np.testing.assert_array_equal(obs[key], split[key])
    cfg = read_json(BASE/'config.json')
    ids = obs['test']
    assert len(ids)==3336
    seeds = cfg['formal_seeds']
    assert seeds==list(range(10,20))
    references = {'R0': source/'run01/local/H.npy', 'R3': source/'run01/async/H.npy'}
    names = obs['conditions']
    assert list(names)==list(design['conditions'])
    taps = [np.load(references.get(s, root/f'{s}_H.npy')) for s in names]
    extractor = FeatureExtractor('abs')
    x = [extractor.feature_extract(torch.from_numpy(h), 4) for h in taps]
    assert all(torch.isfinite(a).all() for a in x)
    reference = read_npz('../S5A_geometry_loss/run01/truth_eval.npz')
    np.testing.assert_array_equal(reference['stride5_index'], obs['stride5_index'])
    feature_differences(root, taps, x, obs, reference['ue_xyz_m'])
    truth = np.load(Path(cfg['data_dir'])/'UE_pos.npy')[ids, :2].astype(np.float32)
    scores = evaluate(root, source, cfg, design['methods'], seeds, names, x, ids, truth)
    summarize(root, scores, names, design['methods'], seeds)
    assert len(scores)==100


if __name__=='__main__':
    main()
