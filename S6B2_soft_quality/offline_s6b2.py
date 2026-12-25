"""Compare confidence schemes and lock the positioning comparison on validation."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0,str(Path('../S6A_quality_diagnosis').resolve()))
from analyze_s6a import read_json, read_npz, write_csv
import json


def confidence(data,thresholds,method,widths=()):
    sub,pair,snr = (data[name] for name in ('ap_mean_r_sub','ap_r_pair','ap_snr_db'))
    tsub,tpair,tsnr = thresholds
    phase = (sub>=tsub)&(pair>=tpair)
    if method=='U0':
        return (phase&(snr>=tsnr)).astype(np.float32)
    if method=='U1':
        return np.ones_like(sub,dtype=np.float32)
    if method=='U2':
        return phase.astype(np.float32)
    if method=='U3':
        return (phase*expit((snr-tsnr)/widths[0])).astype(np.float32)
    assert method=='U4'
    return (expit((sub-tsub)/widths[0])*expit((pair-tpair)/widths[1])*expit((snr-tsnr)/widths[2])).astype(np.float32)


def quality(w,y,cutoff):
    positive = w>0
    effective = w>=cutoff
    s = w.sum(dtype=np.float64)
    squares = np.square(w,dtype=np.float64).sum()
    err = y[positive]
    order = np.argsort(err,kind='stable')
    cum = np.cumsum(w[positive][order],dtype=np.float64)
    weighted_p95 = float(err[order[np.searchsorted(cum,.95*s)]]) if s else None
    return dict(observations=w.size, positive_observations=int(positive.sum()), support=float(positive.mean()),
                support_ge_cutoff=float(effective.mean()), confidence_mass=float(s/w.size),
                kish_coverage=float(s*s/squares/w.size) if squares else 0.,
                per_record_weighted_ap_mean=float(w.sum(axis=1).mean()), records_with_effective_ap=float(effective.any(axis=1).mean()),
                mean_confidence_positive=float(w[positive].mean()) if s else None,
                confidence_p05=float(np.percentile(w,5)), confidence_median=float(np.median(w)),
                confidence_p95=float(np.percentile(w,95)),
                unweighted_active_mae_deg=float(err.mean()) if s else None,
                unweighted_active_p95_deg=float(np.percentile(err,95)) if s else None,
                weighted_mae_deg=float(np.sum(w*y,dtype=np.float64)/s) if s else None,
                weighted_p95_deg=weighted_p95,
                effective_subset_mae_deg=float(y[effective].mean()) if effective.any() else None)


def lock(d, err_val, cfg, root):
    idx = d['validation']
    ci = list(d['conditions']).index(cfg['training_noise'])
    baseline = {}
    rows = []
    options = {'U0':[()], 'U1':[()], 'U2':[()], 'U3':[(a,) for a in cfg['u3_snr_width_db']],
               'U4':[tuple(a) for a in cfg['u4_widths']]}
    chosen = {}
    for group, params in options.items():
        results = []
        for widths in params:
            w = confidence(d,cfg['quality_thresholds'],group,widths)[:,idx][ci]
            stats = quality(w,err_val[ci],cfg['effective_ap_weight'])
            if group=='U0':
                baseline = stats
            eligible = (stats['confidence_mass']>=cfg['min_soft_mass_ratio_vs_u0']*baseline['confidence_mass'] and
                        stats['kish_coverage']>=cfg['min_soft_kish_ratio_vs_u0']*baseline['kish_coverage'])
            row=dict(method=group,widths=json.dumps(widths),eligible_for_soft_selection=int(eligible),**stats)
            results.append((row,widths))
        available=[p for p in results if p[0]['eligible_for_soft_selection'] and p[0]['weighted_mae_deg'] is not None]
        sort = lambda p:(p[0]['weighted_mae_deg'],p[0]['weighted_p95_deg'],-p[0]['confidence_mass'])
        if group in ('U3','U4'):
            row,widths = min(available or [p for p in results if p[0]['weighted_mae_deg'] is not None],key=sort)
        else:
            row,widths = results[0]
        chosen[group] = dict(widths=list(widths),validation_noise_metrics=row)
        for r,p in results:
            rows.append({**r,'locked': int(p==widths)})
    soft = [m for m in ('U3','U4') if chosen[m]['validation_noise_metrics']['eligible_for_soft_selection']]
    plan_methods = ['U0']
    u2 = chosen['U2']['validation_noise_metrics']
    if u2['confidence_mass']>baseline['confidence_mass']:
        plan_methods.append('U2')
    if soft:
        best = min(soft,key=lambda m:chosen[m]['validation_noise_metrics']['weighted_mae_deg'])
        plan_methods.append(best)
    assert len(plan_methods)>1,'No validated quality variant to compare'
    write_csv(root/'validation_quality_scan.csv',rows)
    plan = dict(selection_split='validation',selection_condition=cfg['training_noise'],
                soft_selection='min weighted MAE among eligible; weighted P95 then larger mass for width ties',
                eligibility='mass >= U0 and Kish coverage >= 2*U0 on 10 dB validation',
                reference='U0',training_methods=plan_methods,
                training_states=['measured',cfg['training_noise']],methods=chosen,test_used_for_selection=False)
    (root/'locked_quality_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    print('Locked D2 comparison:',plan_methods,flush=True)
    return plan


def curve(w,y):
    weights, errors = w.ravel(),y.ravel()
    sorting = np.argsort(-weights,kind='stable')
    weight,err = weights[sorting],errors[sorting]
    # Include all tied scores together; hard methods are individual operating points.
    ends = np.flatnonzero((weight>0)&np.r_[weight[1:]!=weight[:-1],True])
    if ends.size>200:
        ends = ends[np.unique(np.linspace(0,len(ends)-1,200).astype(int))]
    cumulative = err.cumsum(dtype=np.float64)
    for k in ends:
        yield dict(threshold=float(weight[k]),observations=int(k+1),coverage=float((k+1)/len(weights)),
                   mae_deg=float(cumulative[k]/(k+1)))


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    root.mkdir(exist_ok=True)
    source=Path(cfg['source'])
    d=read_npz(source/'run01/quality_observations.npz')
    e=read_npz(source/'run01/direction_evaluation.npz')
    for key in ('conditions','stride5_index'):
        np.testing.assert_array_equal(d[key],e[key])
    np.testing.assert_array_equal(confidence(d,cfg['quality_thresholds'],'U0'),d['ap_q1'])
    assert not np.intersect1d(d['validation'],d['test']).size
    err=e['ap_error_deg']
    plan=lock(d,err[:,d['validation']],cfg,root)
    methods=list(plan['methods'])
    weights=np.stack([confidence(d,cfg['quality_thresholds'],m,plan['methods'][m]['widths']) for m in methods])
    assert np.isfinite(weights).all() and ((weights>=0)&(weights<=1)).all()
    stats,counts,curves,dist=[],[],[],[]
    cutoff=cfg['effective_ap_weight']
    states=list(d['conditions'])
    cuts=[0.,.05,.1,.25,.5,.75,1.]
    for mi,m in enumerate(methods):
        for ci,c in enumerate(states):
            for split in ('validation','test'):
                ids=d[split]
                w,y=weights[mi,ci,ids],err[ci,ids]
                context=dict(method=m,condition=c,split=split)
                stats.append(dict(**context,**quality(w,y,cutoff)))
                for label,mask in [('positive',w>0),('ge_cutoff',w>=cutoff)]:
                    count=mask.sum(axis=1)
                    for a in range(5):
                        counts.append(dict(**context,definition=label,aps=a,records=int((count==a).sum()),
                                           fraction=float((count==a).mean())))
                dist.append(dict(**context,bin='0',fraction=float((w==0).mean())))
                for lo,hi in zip(cuts[:-1],cuts[1:]):
                    dist.append(dict(**context,bin=f'({lo:g},{hi:g}]',fraction=float(((w>lo)&(w<=hi)).mean())))
                if split=='test':
                    curves.extend(dict(**context,**r) for r in curve(w,y))
    for name,table in [('offline_summary',stats),('effective_ap_counts',counts),
                       ('confidence_distribution',dist),('error_coverage',curves)]:
        write_csv(root/f'{name}.csv',table)
    np.savez_compressed(root/'quality_weights.npz',weights=weights,methods=methods,conditions=states,
                        **{key:d[key] for key in ('file_number','raw_index','timestamp_s','stride5_index',
                                                 'train','validation','test','original_train')})
    (root/'offline_complete.json').write_text(json.dumps(dict(q1_identical=True,stats_rows=len(stats),
                                                             confidence_weights_use_csi_only=True),indent=2)+'\n')
    print('Offline evaluation complete',flush=True)


if __name__=='__main__':
    main()
