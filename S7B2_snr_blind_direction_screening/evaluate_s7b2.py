"""Evaluate final unaligned charts, paired comparisons, and spatial coverage."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

from prepare_s7b2 import BASE, HERE, S7B1, csv_write, read_json, read_npz, write_json
from evaluate_s7b1 import METRICS, calculate, csv_rows, init, key


def stats(x):
    return float(np.mean(x)), float(np.std(x,ddof=1))


def aggregate(root, rows, cfg, methods):
    byseed = {key(r):r for r in rows}
    assert len(byseed)==len(cfg['conditions'])*len(methods)*len(cfg['formal_seeds'])
    summary, pairs, comparisons = [], [], []
    for state in cfg['conditions']:
        for method in methods:
            run = [byseed[state,method,s] for s in cfg['formal_seeds']]
            out = dict(state=state,method=method,seeds=len(run))
            for metric in METRICS:
                v = [r[metric] for r in run if r[metric] is not None]
                mean, sd = stats(v) if len(v)>1 else (v[0] if v else None,None)
                out.update({f'{metric}_mean':mean,f'{metric}_sd':sd})
            out.update(mirrors=sum(r['orientation']=='reflected' for r in run),
                       undefined=sum(r['orientation']=='undefined' for r in run),
                       collapsed=sum(r['collapsed'] for r in run),
                       mean_direction_loss=float(np.mean([r['mean_direction_loss'] for r in run])))
            out['mirror_rate'] = out['mirrors']/len(run)
            summary.append(out)
            for ctrl in ('D2-U2','Uniform','Top50'):
                if ctrl==method:
                    continue
                refs = [byseed[state,ctrl,s] for s in cfg['formal_seeds']]
                effects=[]
                for a,b in zip(run,refs):
                    d = dict(state=state,method=method,reference=ctrl,seed=a['seed'],
                             delta_MDE=a['MDE']-b['MDE'],delta_P95=a['P95']-b['P95'])
                    effects.append(d)
                    pairs.append(d)
                d_mde, s_mde = stats([r['delta_MDE'] for r in effects])
                d_p95, s_p95 = stats([r['delta_P95'] for r in effects])
                win = sum(r['delta_MDE']<0 for r in effects)
                rel = -d_mde/np.mean([r['MDE'] for r in refs])
                meets = (-d_mde>=cfg['practical_gain_m'] and rel>=cfg['practical_relative_gain']
                         and d_p95<=cfg['p95_tolerance_m'] and win>=cfg['minimum_final_wins'])
                comparisons.append(dict(state=state,method=method,reference=ctrl,delta_MDE=d_mde,MDE_delta_sd=s_mde,
                                        delta_P95=d_p95,P95_delta_sd=s_p95,relative_gain=float(rel),
                                        paired_MDE_wins=win,practical_gain=bool(meets)))
    for name, content in [('summary',summary),('paired_deltas',pairs),('paired_summary',comparisons)]:
        csv_write(root/f'{name}.csv',content)


def coverage(root, cfg, choices, data, truth):
    stored = read_npz(root/'masks.npz')
    schedule = read_npz(root/'inputs/reference_noise_assignments.npz')['level_index']
    base = read_json(BASE/'config.json')
    s5a = (BASE/base['s5a_dir']).resolve()
    geo = read_json(s5a/'geometry_s1_snapshot.json')
    reference = read_npz(s5a/'run01/truth_eval.npz')
    np.testing.assert_array_equal(reference['stride5_index'],data['stride5_index'])
    centers = np.array([a['center_m'] for a in geo['aps']])
    axes = np.array([a['right'] for a in geo['aps']])
    delta = reference['ue_xyz_m'][:,None]-centers
    q_true = np.einsum('nac,ac->na',delta/np.linalg.norm(delta,axis=-1,keepdims=True),
                       axes/np.linalg.norm(axes,axis=-1,keepdims=True)).clip(-1,1)
    error_deg = np.rad2deg(np.abs(np.arcsin(data['q_h'].astype(np.float64))-np.arcsin(q_true)))
    ids = data['test']
    xy = np.floor(truth/cfg['region_m']).astype(int)
    bins, index, count = np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    index = index.ravel()
    midpoints = (bins+.5)*cfg['region_m']
    counts, regions, strat = [],[],[]
    for i,state in enumerate(cfg['conditions']):
        for name, candidate in choices.items():
            m = stored['masks'][i,list(stored['candidates']).index(candidate)]
            common = dict(state=state,method=name,candidate=candidate)
            for split in ('train','validation','original_train','test'):
                ix = data[split]
                active = m[ix]
                records = active.sum(axis=1)
                good = (active & (error_deg[i,ix]<=10)).sum(axis=1)
                vals = error_deg[i,ix][active]
                counts.append(dict(**common,split=split,records=len(ix),ap_coverage=float(active.mean()),
                                   ge1=float(np.mean(records>=1)),ge2=float(np.mean(records>=2)),
                                   accurate_ge1=float(np.mean(good>=1)),accurate_ge2=float(np.mean(good>=2)),
                                   projection_MAE_deg=float(vals.mean()) if len(vals) else None))
            qualified = m[ids]
            angles = error_deg[i,ids]
            for j,center in enumerate(midpoints):
                active = qualified[index==j]
                r = active.sum(axis=1)
                good = (active & (angles[index==j]<=10)).sum(axis=1)
                regions.append(dict(**common,x_m=center[0],y_m=center[1],records=int(count[j]),
                                    ap_coverage=float(active.mean()),ge1=float(np.mean(r>=1)),ge2=float(np.mean(r>=2)),
                                    accurate_ge1=float(np.mean(good>=1)),accurate_ge2=float(np.mean(good>=2))))
            for lvl,label in enumerate(cfg['levels']):
                for a in range(4):
                    mask = schedule[i,ids,a]==lvl
                    retained = qualified[:,a][mask]
                    ang = angles[:,a][mask][retained]
                    strat.append(dict(**common,level=label,ap=a,observations=len(retained),
                                      selected=int(retained.sum()),ap_coverage=float(retained.mean()) if len(retained) else None,
                                      projection_MAE_deg=float(ang.mean()) if len(ang) else None))
    for name, content in [('coverage',counts),('spatial_coverage',regions),('coverage_by_ap_and_noise',strat)]:
        csv_write(root/f'{name}.csv',content)


def main():
    cfg = read_json(HERE/'config.json')
    root = HERE/cfg['output']
    log_name = 'training.log'
    if '--homogeneous' in sys.argv:
        cfg['conditions'] = cfg['levels']
        root = root/'homogeneous'
        log_name = 'level_training.log'
    selection = read_json(root/'selection.json')
    assert not selection['test_used']
    data = read_npz(root/'inputs/direction_observations.npz')
    base = read_json(BASE/'config.json')
    ids = data['test']
    truth = np.load(Path(base['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    init(ids,truth)
    cache = root/'metric_cache'
    cache.mkdir(exist_ok=True)
    scored = {}
    with ProcessPoolExecutor(max_workers=cfg['metric_workers']) as executor:
        while True:
            path = root/'progress.json'
            design = read_json(path) if path.exists() else dict(rows=[],complete=False)
            pending = {}
            for r in design['rows']:
                pred = r['prediction']
                if pred in scored:
                    continue
                saved = cache/f'{r["state"]}_{r["method"]}_{r["seed"]}.json'
                if saved.exists():
                    scored[pred] = read_json(saved)
                else:
                    pending.setdefault(pred,saved)
            for (pred,saved),metrics in zip(pending.items(),executor.map(calculate,pending)):
                write_json(saved,metrics)
                scored[pred] = metrics
            if pending:
                print(f'{len(scored)} distinct final predictions scored',flush=True)
            if design['complete']:
                break
            if 'Traceback' in (HERE/log_name).read_text(errors='replace'):
                raise RuntimeError('Training stopped before producing a complete final manifest.')
            if not pending:
                time.sleep(6)
    rows = [{**r,**scored[r['prediction']]} for r in design['rows']]
    csv_write(root/'per_seed_metrics.csv',rows)
    aggregate(root,rows,cfg,selection['formal'])
    coverage(root,cfg,selection['formal'],data,truth)
    history = [r for r in csv_rows(S7B1/'summary.csv') if r['method'] in ('D2-U2','D2-S7A-Fixed','D2-Top50%')]
    csv_write(root/'homogeneous_s7b1_reference.csv',history)
    write_json(root/'evaluation_complete.json',dict(rows=len(rows), unique_predictions=len(scored),
               tested_methods=list(selection['formal']), test_used_for_selection=False))


if __name__=='__main__':
    main()
