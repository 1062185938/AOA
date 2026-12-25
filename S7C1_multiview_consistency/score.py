"""Score locked predictions, comparing all views at the same original position."""
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from train import (root,legacy,labels,seeds,cfg,BASE,read_json,write_json,read_npz,csv_rows,csv_write)
from evaluate_s6c import init,score,METRICS


def evaluate(item):
    r,j=item
    with np.load(r['chart']) as f:
        assert list(f['views'])==labels
        xy=f['xy']
    clean=xy[0]
    paired=xy[j]-clean
    dist=np.linalg.norm(paired,axis=1)
    v=score(xy[j])
    assert all(np.isfinite(v[m]) for m in METRICS)
    return dict(method=r['method'],weight=r['weight'],seed=r['seed'],level=labels[j],**v,
                mirror=int(v['orientation']=='reflected'),mean_shift=float(dist.mean()),
                shift_P95=float(np.percentile(dist,95)),shift_rms=float(np.sqrt(np.mean(dist**2))),
                shift_x=float(paired[:,0].mean()),shift_y=float(paired[:,1].mean()),
                systematic_shift=float(np.linalg.norm(paired.mean(axis=0))))


def main():
    plan=read_json(root/'selection.json')
    assert not plan['test_used']
    rerun=(root/'formal_final.csv').exists()
    design=csv_rows(root/('formal_final.csv' if rerun else 'formal_results.csv'))
    assert len(design)==12
    ids=read_npz(root/'split_indices.npz')['test']
    truth=np.load(Path(read_json(BASE/'config.json')['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    init(ids,truth)
    timing=[]
    curves=[]
    exposure={int(r['seed']):r for r in csv_rows(root/'formal_exposure.csv')}
    for s in seeds:
        rows=[r for r in design if int(r['seed'])==s]
        assert len({r['first_triplets'] for r in rows})==1 and len(rows)==4
    for row in design:
        m,s=row['method'],int(row['seed'])
        sample=exposure[s]
        assert int(row['steps'])*100==int(sample['steps'])==13400
        np.testing.assert_array_equal(read_npz(row['chart'])['index'],ids)
        assert float(row['weight'])==plan['weights'].get(m,0)
        losses=csv_rows(Path(row['train_dir'])/'loss.csv')
        assert len(losses)==100
        for r in losses:
            h=float(r['h'])
            tc=float(r['triplet'])
            cons=float(r.get('consistency',0))
            w=float(row['weight'])*np.clip((int(r['epoch'])-cfg['warmup_epochs'])/cfg['ramp_epochs'],0,1)
            reg=cons*w
            np.testing.assert_allclose(float(r['total']),tc+5*h+reg,atol=1e-5,rtol=1e-4)
            curves.append(dict(method=m,seed=s,epoch=r['epoch'],total=r['total'],triplet=tc,
                               horizontal=h,consistency=cons,lambda_cons=w,weighted_consistency=reg,lr=r['lr']))
        n=int(sample['source_exposures'])
        two=m in ('C2','C3')
        mix=m in ('C1','C3')
        clean=int(sample['measured']) if mix else n
        timing.append(dict(method=m,seed=s,optimizer_updates=13400,triplets=sample['triplets'],
                           unique_source_occurrences=n,supervised_measured=clean,supervised_noisy=n-clean,
                           consistency_pairs=n*int(two),forward_views=n*(1+int(two)),
                           historical=row['source']=='S7B2',packed_3_seed_training_s=row['seconds']))
    csv_write(root/'epoch_losses.csv',curves)
    csv_write(root/'compute.csv',timing)
    cache=root/'metrics_cache'
    if rerun:
        cache=root/'metrics_replay'
        cache.mkdir(exist_ok=True)
        for old in (root/'metrics_cache').glob('C[123]_*.json'):
            if not (cache/old.name).exists():
                (cache/old.name).write_bytes(old.read_bytes())
    cache.mkdir(exist_ok=True)
    records=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        items=[(row,j) for row in design for j in range(len(labels))]
        todo=[]
        for r,j in items:
            p=cache/f"{r['method']}_{r['seed']}_{j}.json"
            if not p.exists():
                todo.append(((r,j),p))
        for (task,p),res in zip(todo,pool.map(evaluate,[k[0] for k in todo])):
            write_json(p,res)
        for row,j in items:
            records.append(read_json(cache/f"{row['method']}_{row['seed']}_{j}.json"))
    assert len(records)==84
    for r in records:
        r['seed']=int(r['seed'])
        r['weight']=float(r['weight'])
    csv_write(root/'per_seed_metrics.csv',records)
    by={(r['method'],r['level'],r['seed']):r for r in records}
    summaries,pairs,paired=[] ,[],[]
    for m in ('C0','C1','C2','C3'):
        for level in labels:
            rows=[by[m,level,z] for z in seeds]
            a=dict(method=m,level=level,weight=rows[0]['weight'],mirrors=sum(r['mirror'] for r in rows),
                   mirror_rate=float(np.mean([r['mirror'] for r in rows])),collapsed=sum(r['collapsed'] for r in rows))
            for k in (*METRICS,'mean_shift','shift_P95','shift_rms','shift_x','shift_y','systematic_shift'):
                x=[r[k] for r in rows]
                a[k+'_mean']=float(np.mean(x))
                a[k+'_sd']=float(np.std(x,ddof=1))
            summaries.append(a)
            if m=='C1':
                continue
            for ref in (['C1','C0'] if m!='C0' else ['C1']):
                group=[]
                for z in seeds:
                    d={f'delta_{k}':by[m,level,z][k]-by[ref,level,z][k] for k in ('MDE','P95','mean_shift','shift_P95','TW','CT','KS','RD')}
                    group.append(d)
                    pairs.append(dict(method=m,baseline=ref,seed=z,level=level,**d))
                paired.append(dict(method=m,baseline=ref,level=level,MDE_wins=sum(v['delta_MDE']<0 for v in group),
                                  **{f'{k}_mean':float(np.mean([r[k] for r in group])) for k in d},
                                  **{f'{k}_sd':float(np.std([r[k] for r in group],ddof=1)) for k in d}))
    old={int(r['seed']):r for r in csv_rows(legacy/'per_seed_metrics.csv') if r['method']=='Uniform' and r['state']=='measured'}
    for s in seeds:
        for name in METRICS:
            np.testing.assert_allclose(float(old[s][name]),read_json(root/'metrics_cache'/f'C0_{s}_0.json')[name],atol=1e-6)
    for z in seeds:
        for l in labels:
            for m in ('C2','C3'):
                assert np.isfinite(by[m,l,z]['MDE'])
    csv_write(root/'summary.csv',summaries)
    csv_write(root/'paired_deltas.csv',pairs)
    csv_write(root/'paired_summary.csv',paired)
    write_json(root/'evaluated.json',dict(seeds=seeds,views=labels,formal_charts=len(design),scores=len(records),
                     baseline_check='Archived S7-B2 clean verified. Matched replay used if formal_final exists',selection=plan))
    print('Evaluated 84 outputs',flush=True)


if __name__=='__main__':
    while not (root/'trained.json').exists():
        if 'Traceback' in (root.parent/'training.log').read_text(errors='ignore').split('S7C1 start')[-1]:
            raise RuntimeError('Training stopped before final selection')
        time.sleep(6)
    main()
