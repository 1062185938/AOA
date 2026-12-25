"""Lock validation parameters and evaluate paired S6B1 direction errors."""

from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path('../S6A_quality_diagnosis').resolve()))
from analyze_s6a import block_codes, error_table, paired_ci, read_json, read_npz, write_csv


def error(q, truth):
    return np.degrees(np.abs(np.arcsin(np.clip(q.astype(np.float64),-1,1))-np.arcsin(truth)))


def lock(cfg, d, val_truth, root):
    assert cfg['selection_split']=='validation' and cfg['selection_scope']=='pooled_Q1'
    validation = d['validation']
    q1 = d['q1'][:,validation]
    val_error = error(d['q_h'][:,validation],val_truth[...,None])
    candidates, ranking = [], {}
    schemes = ('equal','inverse_residual','r_sub')
    selected = [0]
    per_condition = []
    for i,(f,p) in enumerate(zip(d['families'],d['parameters'])):
        err = val_error[...,i]
        stats = error_table(err[q1])
        candidates.append(dict(family=f,parameter=float(p),q1_observations=int(q1.sum()),q1_mae_deg=stats['mae_deg'],
                               q1_p95_deg=stats['p95_deg'],all_mae_deg=float(err.mean()),
                               q1_condition_weight='observation_count'))
        ranking[i] = (stats['mae_deg'],stats['p95_deg'], -float(p) if f=='inverse_residual' else float(p))
        for j,c in enumerate(d['conditions']):
            for scope, errors in [('all',err[j].ravel()),('Q1',err[j][q1[j]])]:
                per_condition.append(dict(family=f,parameter=float(p),condition=c,scope=scope,
                                          observations=len(errors),**error_table(errors)))
    for scheme in schemes[1:]:
        selected.append(min(np.flatnonzero(d['families']==scheme),key=ranking.get))
    for i,row in enumerate(candidates):
        row['selected']=int(i in selected)
    write_csv(root/'validation_scan.csv',candidates)
    write_csv(root/'validation_by_condition.csv',per_condition)
    plan = dict(selection='pooled validation Q1 MAE, then P95, then closer to equal weights',
                shared_parameters_across_noise=True,test_used_for_selection=False,
                validation_records=len(validation),
                q1_observations_by_condition={str(c):int(m.sum()) for c,m in zip(d['conditions'],q1)},
                methods={s:dict(parameter=float(d['parameters'][i]),validation_q1_mae_deg=ranking[i][0])
                         for s,i in zip(schemes,selected)})
    (root/'locked_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    print('Locked validation plan',plan['methods'],flush=True)
    return schemes,selected


def summarize(cfg, d, selected, errors, baseline, methods, root):
    labels = block_codes(d,cfg['bootstrap_block_s'])
    blocks = np.broadcast_to(labels[:,None],(len(labels),4))
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    split_indices = {s:d[s] for s in ('train','validation','test')}
    split_indices['all_records']=np.arange(len(labels))
    grouped,deltas = [],[]
    for ci,c in enumerate(d['conditions']):
        gate = d['q1'][ci]
        scopes = {'all':np.ones_like(gate),'Q1':gate}
        for scope, mask in scopes.items():
            for split,ids in split_indices.items():
                groups = [('all',mask)]
                if split=='test':
                    groups.extend((f'AP {name}',mask & (np.arange(4)==i)[None,:]) for i,name in enumerate('ABCD'))
                    groups.extend((f'cf{f:02d}',mask & (d['file_number']==f)[:,None]) for f in (2,3,4))
                for group,keep in groups:
                    local = keep[ids]
                    y0 = baseline[ci,ids][local]
                    q1_total = int(local.sum())
                    block_key = blocks[ids][local]
                    for mi,method in enumerate(methods):
                        y = errors[ci,ids,:,mi][local]
                        eff = d['effective_pairs'][ci,ids,:,selected[mi]][local]
                        stats = error_table(y)
                        grouped.append(dict(condition=c,split=split,scope=scope,group=group,method=method,
                                            observations=q1_total,records=int(local.any(axis=1).sum()),
                                            effective_pairs_mean=float(eff.mean()) if eff.size else None,**stats))
                        if mi==0 or split!='test':
                            continue
                        delta = y-y0
                        n = len(delta)
                        ci_lo=ci_hi=nblocks=None
                        if n and group=='all':
                            a,b = np.arange(n),np.arange(n,2*n)
                            ci_lo,ci_hi,nblocks = paired_ci(np.concatenate((y0,y)),a,b,np.tile(block_key,2),
                                                           cfg['bootstrap_draws'],rng)
                        deltas.append(dict(condition=c,split=split,scope=scope,group=group,method=method,
                                           observations=n,delta_mae_deg=float(delta.mean()) if n else None,
                                           delta_p95_deg=stats['p95_deg']-float(np.percentile(y0,95)) if n else None,
                                           paired_delta_p05_deg=float(np.percentile(delta,5)) if n else None,
                                           paired_delta_median_deg=float(np.median(delta)) if n else None,
                                           paired_delta_p95_deg=float(np.percentile(delta,95)) if n else None,
                                           improvement_fraction=float((delta< -1e-5).mean()) if n else None,
                                           harm_gt_1deg=float((delta>1).mean()) if n else None,
                                           mae_ci_low_deg=ci_lo,mae_ci_high_deg=ci_hi,time_blocks=nblocks))
    write_csv(root/'summary.csv',grouped)
    write_csv(root/'paired_test_summary.csv',deltas)
    return grouped,deltas


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    verified = read_json(root/'preparation.json')
    assert verified['exact_s6a_equal_directions_and_q1'] and not verified['truth_used']
    d = read_npz(root/'candidate_directions.npz')
    archive = read_npz(Path(cfg['s6a_dir'])/'run01/direction_evaluation.npz')
    for key in ('conditions','stride5_index'):
        np.testing.assert_array_equal(d[key],archive[key])
    assert not np.intersect1d(d['validation'],d['test']).size
    truth = archive['q_true']
    methods,selected = lock(cfg,d,truth[d['validation']],root)
    q = d['q_h'][...,selected]
    y = error(q,truth[...,None])
    np.testing.assert_array_equal(y[...,0].astype(np.float32),archive['ap_error_deg'])
    grouped,deltas = summarize(cfg,d,selected,y,y[...,0],methods,root)
    np.savez_compressed(root/'paired_observations.npz',conditions=d['conditions'],methods=methods,
                        q_h=q,ap_error_deg=y.astype(np.float32),
                        delta_abs_error_deg=(y-y[...,:1]).astype(np.float32),
                        effective_pairs=d['effective_pairs'][...,selected], q1=d['q1'], q_true=truth,
                        **{key:d[key] for key in ('file_number','raw_index','timestamp_s','stride5_index',
                                                 'train','validation','test','original_train')})
    (root/'verification.json').write_text(json.dumps(dict(test_records=len(d['test']),validation_records=len(d['validation']),
                                                         summary_rows=len(grouped),paired_rows=len(deltas),
                                                         selected_on_validation_only=True,models_trained=0),indent=2)+'\n',
                                          encoding='utf-8')
    print(f'{len(grouped)} metric rows and {len(deltas)} paired summaries saved',flush=True)


if __name__=='__main__':
    main()
