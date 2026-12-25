"""Evaluate CSI-only quality on the frozen train, validation and test splits."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


PRIMARY = 'fit_residual_deg'
SPLITS = ('train', 'validation', 'test')
SCOPES = ('all', 'Q1')
METRICS_AP = (PRIMARY, 'fit_unwrapped_residual_deg', 'abs_fit_slope_rad_mhz', 'fit_detrended_r',
              'mean_r_sub', 'r_pair', 'snr_db', 'disagreement_deg', 'power_db', 'delay_spread_ns')
METRICS_PAIR = (PRIMARY, 'fit_unwrapped_residual_deg', 'fit_slope_rad_mhz', 'abs_fit_slope_rad_mhz', 'fit_detrended_r',
                'r_sub', 'ap_mean_r_sub', 'ap_r_pair', 'ap_snr_db', 'snr_db', 'disagreement_deg', 'power_db', 'delay_spread_ns')
BASE = {'ap': ('mean_r_sub', 'r_pair', 'snr_db'), 'pair': ('ap_mean_r_sub', 'ap_r_pair', 'ap_snr_db')}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_npz(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}


def write_csv(path, rows):
    assert rows
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometric_q(data, cfg):
    truth = read_npz(Path(cfg['s5a_dir'])/'run01/truth_eval.npz')
    np.testing.assert_array_equal(truth['stride5_index'], data['stride5_index'])
    geo = read_json(Path(cfg['s1_dir'])/'geometry.json')
    ap = np.array([g['center_m'] for g in geo['aps']])
    axes = np.array([g['right'] for g in geo['aps']])
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    delta = truth['ue_xyz_m'][:, None]-ap
    delta /= np.linalg.norm(delta, axis=-1, keepdims=True)
    return np.einsum('nad,ad->na', delta, axes).clip(-1,1)


def error_table(x):
    if not len(x):
        return dict(mae_deg=None, rmse_deg=None, p50_deg=None, p95_deg=None, error_gt_10deg=None, error_gt_20deg=None)
    return dict(mae_deg=float(x.mean()), rmse_deg=float(np.sqrt(np.square(x).mean())), p50_deg=float(np.median(x)),
                p95_deg=float(np.percentile(x,95)), error_gt_10deg=float((x>10).mean()), error_gt_20deg=float((x>20).mean()))


def corr(x, y):
    if len(x)<3:
        return None
    a, b = x-x.mean(dtype=np.float64), y-y.mean(dtype=np.float64)
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/n) if n>0 else None


def sroc(score, error):
    bad = error>10
    p, n = int(bad.sum()), int((~bad).sum())
    if not p or not n:
        return None
    ranks = rankdata(score)
    return float((ranks[bad].sum()-p*(p+1)*.5)/(p*n))


def partial_rank(x, y, covariates):
    if len(x)<50:
        return None
    rank_x, rank_y = rankdata(x), rankdata(y)
    design = np.column_stack((np.ones(len(x)), *[rankdata(c)/len(x) for c in covariates]))
    target = np.column_stack((rank_x, rank_y))
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    left = target-design@coeff
    return corr(left[:,0], left[:,1])


def validation_percentile(validation, testing):
    v = np.sort(validation)
    return (np.searchsorted(v, testing, side='left')+np.searchsorted(v, testing, side='right'))/(2*len(v))


def block_codes(data, seconds):
    labels = np.empty(len(data['file_number']), dtype=np.int64)
    for file_id in (2,3,4):
        within = data['file_number']==file_id
        time = data['timestamp_s'][within].astype(np.float64)
        labels[within] = file_id*100000+np.floor((time-time.min())/seconds).astype(int)
    return labels


def paired_ci(err, a, b, code, draws, rng):
    """Resample time blocks within each file for a paired retained-MAE difference."""
    labels, index = np.unique(code, return_inverse=True)
    total = np.zeros((draws,4))
    terms = np.column_stack([np.bincount(index[use], weights=err[use], minlength=len(labels))
                             for use in (a,b)] +
                            [np.bincount(index[use], minlength=len(labels)) for use in (a,b)])
    for file_id in np.unique(labels//100000):
        groups = terms[labels//100000==file_id]
        take = rng.integers(len(groups), size=(draws,len(groups)))
        total+=groups[take].sum(axis=1)
    support = (total[:,2:]>0).all(axis=1)
    valid = total[support]
    if not len(valid):
        return None, None, len(labels)
    differences = valid[:,1]/valid[:,3]-valid[:,0]/valid[:,2]
    bounds = np.percentile(differences, [2.5,97.5])
    return float(bounds[0]), float(bounds[1]), len(labels)


def metrics_for(d, level, i):
    names = METRICS_AP if level=='ap' else METRICS_PAIR
    v = {}
    for name in names:
        original = 'fit_slope_rad_mhz' if level=='pair' and name=='abs_fit_slope_rad_mhz' else name
        key = f'{level}_{original}'
        if level=='pair' and name.startswith('ap_'):
            v[name] = np.broadcast_to(d[name][i, ...,None], d['pair_q_h'][i].shape)
        elif name!=original:
            v[name] = np.abs(d[key][i])
        else:
            v[name] = d[key][i]
    return v


def cohort(data, i, level, scope):
    gate = data['ap_q1'][i]
    if scope=='all':
        gate = np.ones_like(gate)
    if scope=='Q1_measured':
        gate = data['ap_q1'][0]
    if scope=='Q1_original_snr':
        gate = data['ap_q1_original_snr'][i]
    if level=='pair':
        gate = np.broadcast_to(gate[...,None], data['pair_q_h'][i].shape)
    return gate


def flatten(x, ids, mask):
    return x[ids][mask[ids]]


def directional_summary(d, ap_error, pair_error):
    rows = []
    groups = {'all_records': np.arange(d['ap_q_h'].shape[1]), **{s:d[s] for s in SPLITS}}
    for i, c in enumerate(d['conditions']):
        for level, target in [('ap', ap_error[i]), ('pair', pair_error[i])]:
            for split, ids in groups.items():
                for scope in (*SCOPES, 'Q1_measured', 'Q1_original_snr'):
                    mask = cohort(d, i, level, scope)
                    grouped = mask[ids].reshape(len(ids), -1)
                    rows.append(dict(condition=c, level=level, split=split, scope=scope,
                                     observations=int(grouped.sum()), records_any=int(grouped.any(axis=1).sum()),
                                     coverage=float(grouped.mean()), **error_table(flatten(target, ids, mask))))
    return rows


def correlations(d, i, c, level, scope, metrics, err):
    mask = cohort(d, i, level, scope)
    rows = []
    for split, ids in [(s,d[s]) for s in SPLITS]+[('all_records',np.arange(len(err)))]:
        subgroups = [('all',mask)]
        if split=='test':
            dim = err.ndim
            for a, ap in enumerate('ABCD'):
                keep = np.arange(4)==a
                subgroups.append((f'AP {ap}', mask & (keep if dim==2 else keep[:,None])))
            for file_id in (2,3,4):
                keep = d['file_number']==file_id
                subgroups.append((f'cf{file_id:02d}', mask & keep.reshape(-1, *(1,)*(dim-1))))
            if level=='pair':
                for k in range(6):
                    subgroups.append((f'pair {k+1}', mask & (np.arange(6)==k)))
        for group, keep in subgroups:
            y = flatten(err, ids, keep)
            ranks = rankdata(y)
            for metric, values in metrics.items():
                x = flatten(values, ids, keep)
                rows.append(dict(condition=c, level=level, split=split, scope=scope, group=group, metric=metric,
                                 observations=len(y), spearman=corr(rankdata(x), ranks), pearson=corr(x, y)))
    return rows


def validation_bins(d, i, c, level, scope, metrics, err, num):
    mask = cohort(d, i, level, scope)
    val, test = d['validation'], d['test']
    y = flatten(err, test, mask)
    rows = []
    for metric, values in metrics.items():
        reference = flatten(values, val, mask)
        x = flatten(values, test, mask)
        if not len(reference) or not len(x):
            continue
        cuts = np.unique(np.quantile(reference, np.linspace(0,1,num+1)[1:-1]))
        bin_ids = np.searchsorted(cuts, x, side='right')
        for b in range(len(cuts)+1):
            within = bin_ids==b
            rows.append(dict(condition=c, level=level, split='test', scope=scope, metric=metric, bin=b+1,
                             lower=None if b==0 else float(cuts[b-1]), upper=None if b==len(cuts) else float(cuts[b]),
                             observations=int(within.sum()), validation_reference_count=len(reference),
                             metric_median=float(np.median(x[within])) if within.any() else None,
                             **error_table(y[within])))
    return rows


def risk_experiment(d, i, c, level, scope, metrics, error, blocks, cfg, rng):
    mask = cohort(d, i, level, scope)
    val, test = d['validation'], d['test']
    ref = {name:flatten(metrics[name], val, mask) for name in (*BASE[level], PRIMARY)}
    ev = {name:flatten(metrics[name], test, mask) for name in ref}
    y = flatten(error,test,mask)
    nval = len(ref[PRIMARY])
    if nval<50 or len(y)<50:
        return dict(condition=c, level=level, scope=scope, validation=nval, test=len(y), status='insufficient_support',
                    residual_spearman=None, residual_partial_q1_spearman=None,
                    residual_partial_q1_and_pair_r_sub_spearman=None,
                    q1_spearman=None, augmented_spearman=None, q1_auc_error_gt_10deg=None,
                    augmented_auc_error_gt_10deg=None), []
    controls = [ev[name] for name in BASE[level]]
    control_strict = controls+[flatten(metrics['r_sub'],test,mask)] if level=='pair' else controls
    risk_q1 = np.stack([validation_percentile(-ref[name],-ev[name]) for name in BASE[level]]).mean(axis=0)
    risk_res = validation_percentile(ref[PRIMARY], ev[PRIMARY])
    risk_aug = .75*risk_q1+.25*risk_res
    y_rank = rankdata(y)
    qualities = dict(condition=c, level=level, scope=scope, validation=nval, test=len(y), status='ok',
                     residual_spearman=corr(rankdata(ev[PRIMARY]), y_rank),
                     residual_partial_q1_spearman=partial_rank(ev[PRIMARY],y,controls),
                     residual_partial_q1_and_pair_r_sub_spearman=partial_rank(ev[PRIMARY],y,control_strict),
                     q1_spearman=corr(rankdata(risk_q1),y_rank), augmented_spearman=corr(rankdata(risk_aug),y_rank),
                     q1_auc_error_gt_10deg=sroc(risk_q1,y), augmented_auc_error_gt_10deg=sroc(risk_aug,y))
    codes = np.broadcast_to(blocks.reshape(-1,*(1,)*(mask.ndim-1)),mask.shape)
    ids = flatten(codes,test,mask)
    ordering = [np.argsort(s, kind='stable') for s in (risk_q1,risk_aug,risk_res)]
    ret = []
    for fraction in cfg['keep_fractions']:
        k = int(np.ceil(len(y)*fraction))
        keep = [o[:k] for o in ordering]
        q1, aug, res = (error_table(y[ix]) for ix in keep)
        lower, upper, nblocks = paired_ci(y, *keep[:2], ids, cfg['bootstrap_draws'], rng)
        ret.append(dict(condition=c, level=level, scope=scope, available=len(y), retained=k,
                        fraction=fraction, q1_mae_deg=q1['mae_deg'], plus_residual_mae_deg=aug['mae_deg'],
                        residual_only_mae_deg=res['mae_deg'], q1_p95_deg=q1['p95_deg'], plus_residual_p95_deg=aug['p95_deg'],
                        residual_only_p95_deg=res['p95_deg'], delta_mae_deg=aug['mae_deg']-q1['mae_deg'],
                        delta_p95_deg=aug['p95_deg']-q1['p95_deg'], conditional_delta_mae_ci_low_deg=lower,
                        conditional_delta_mae_ci_high_deg=upper, time_blocks=nblocks))
    return qualities, ret


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    source = read_json(root/'preparation.json')
    assert source['clean_local_taps_direction_gate_bitwise_match']
    d = read_npz(root/'quality_observations.npz')
    assert list(d['conditions'])==list(cfg['noise_conditions'])
    qat = geometric_q(d, cfg)
    ap_error = np.degrees(np.abs(np.arcsin(d['ap_q_h'].astype(np.float64))-np.arcsin(qat)))
    pair_error = np.degrees(np.abs(np.arcsin(d['pair_q_h'].astype(np.float64))-np.arcsin(qat[...,None])))
    np.savez_compressed(root/'direction_evaluation.npz', conditions=d['conditions'], stride5_index=d['stride5_index'],
                        q_true=qat, ap_error_deg=ap_error.astype(np.float32), pair_error_deg=pair_error.astype(np.float32))
    blocks = block_codes(d,cfg['bootstrap_block_s'])
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    cs, bins, quality, kept = [], [], [], []
    for i, condition in enumerate(d['conditions']):
        for level, error in [('ap',ap_error[i]), ('pair',pair_error[i])]:
            values = metrics_for(d, level, i)
            for scope in SCOPES:
                cs.extend(correlations(d, i, condition, level, scope, values, error))
                bins.extend(validation_bins(d, i, condition, level, scope, values, error,cfg['quantile_bins']))
                result, retained = risk_experiment(d, i, condition, level, scope, values, error, blocks, cfg, rng)
                quality.append(result)
                kept.extend(retained)
        print(f'{condition}: correlations, bins and locked test comparisons complete', flush=True)
    for name, table in [('error_and_coverage',directional_summary(d,ap_error,pair_error)), ('correlations',cs),
                        ('validation_binned_test',bins), ('residual_incremental',quality), ('matched_coverage',kept)]:
        write_csv(root/f'{name}.csv', table)
    verify = dict(records=len(qat), test_records=len(d['test']), correlation_rows=len(cs), binned_rows=len(bins),
                  incremental_rows=len(quality), matched_coverage_rows=len(kept), training_runs=0)
    (root/'analysis_verification.json').write_text(json.dumps(verify, indent=2)+'\n', encoding='utf-8')


if __name__=='__main__':
    main()
