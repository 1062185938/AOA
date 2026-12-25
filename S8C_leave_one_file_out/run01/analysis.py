"""Paired out-of-file analysis, frozen predictions only."""
from experiment import *
from scipy.spatial import cKDTree
from scipy.stats import t
from collections import defaultdict
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(file):
    with open(file) as h:return list(csv.DictReader(h))
def metrics(e):
    return dict(MDE=float(e.mean()),P95=float(np.percentile(e,95)),median=float(np.median(e)),RMSE=float(np.mean(e**2)**.5),under1=float((e<1).mean()))
def block(d,name):
    return np.stack([d['xy'][np.where((d['method']==name)&(d['seed'].astype(str)==str(j)))[0][0]] for j in (seeds if name!=methods[-1] else ['fixed'])])
ref=np.load(old/'predictions.npz')
idx=ref['index']
detail=[];folds=[];comparison=[];ident=[];tables=[];series=[];paired=[]
r=Path(cfg['data_dir'])
pos=np.load(r/'UE_pos.npy')[:,:2]
maps={}
for f in [2,3,4]:
    folder=root/f'cf{f:02d}'
    while not (folder/'scored.npz').exists():
        if 'Traceback' in (here/'eval2.log').read_text():raise RuntimeError('score failed')
        time.sleep(5)
    v=np.load(folder/'scored.npz')
    s=np.load(folder/'split_indices.npz')
    ground=v['truth']
    order=v['index']
    ids=v['paired']
    mask=v['qualified']
    msk=mask>=2
    assert np.array_equal(order[ids],idx[s['file_number'][idx]==f])
    train=s['train']
    orig=np.setdiff1d(np.arange(16681),idx)
    same=orig[s['file_number'][orig]==f]
    orig_gap=cKDTree(s['timestamp_s'][same,None]).query(s['timestamp_s'][order[ids],None])[0]
    orig_space=cKDTree(pos[orig]).query(ground[ids])[0]
    assert np.all(v['time_gap']>5)
    summary=dict(holdout=f,train=len(train),test=len(order),paired=len(ids),steps=(len(train)+99)//100,
        nearest_s=v['time_gap'].min(),min_s_old=orig_gap.min(),median_s_old=np.median(orig_gap),max_s_old=orig_gap.max(),
        median_m=float(np.median(v['nearest_m'])),median_m_paired=float(np.median(v['nearest_m'][ids])),old_m=float(np.median(orig_space)),
        near10cm=int((v['nearest_m']<.1).sum()),near1m=int((v['nearest_m']<1).sum()),multi=int(msk.sum()),multi_frac=msk.mean(),
        **{'AP'+str(j):int((mask==j).sum()) for j in range(5)})
    folds.append(summary)
    print(summary,flush=True)
    tables.extend(read(folder/'per_seed.csv'))
    strict=np.load(folder/'classical.npz')
    assert np.array_equal(np.isfinite(strict['strict']).all(-1),msk)
    y=np.stack([block(v,m) if m!=methods[-1] else np.repeat(v['xy'][-1:],3,axis=0) for m in methods])
    err=np.linalg.norm(y-ground,axis=-1)
    baseerr=np.stack([np.linalg.norm(block(ref,m)-pos[idx].astype('d'),axis=-1)[:,s['file_number'][idx]==f] for m in methods[:-1]]+[np.broadcast_to(np.linalg.norm(block(ref,methods[-1])[0]-pos[idx].astype('d'),axis=-1)[s['file_number'][idx]==f],(3,len(ids)))])
    np.testing.assert_allclose(baseerr[-1],err[-1][:,ids],atol=1e-6,rtol=0)
    assert np.array_equal(ref['truth'][s['file_number'][idx]==f],ground[ids].astype('f'))
    # Historical random test order -> increasing held-out indices for boolean subsetting.
    baseerr=baseerr[:,:,np.argsort(ids)]
    cross=np.zeros(len(order),bool);cross[ids]=True
    np.testing.assert_allclose(baseerr[-1],err[-1][:,cross],atol=1e-6,rtol=0)
    np.testing.assert_array_equal(idx[s['file_number'][idx]==f][np.argsort(ids)],order[cross])
    maps[f]=dict(xy=y,truth=ground,mask=mask,errors=err,xyz_idx=order,ap=msk,paired=cross,old=baseerr,near=v['nearest_m'])
    for j,k in enumerate(order):ident.append(dict(test_file=f,index=int(k),raw_index=s['raw_index'][k],time_s=s['timestamp_s'][k],
                   time_gap_s=v['time_gap'][j],nearest_m=v['nearest_m'][j],qualified=mask[j],old_test=int(cross[j])))
for k in maps[2]:
    assert k in maps[3]
write_csv(root/'folds.csv',folds)
write_csv(root/'records.csv',ident)
write_csv(root/'per_seed.csv',tables)
assert len(tables)==48
assert np.array_equal(np.sort([int(i['index']) for i in ident]),np.arange(16681))
assert sum(int(i['old_test']) for i in ident)==3336
summary=[]
for f in [2,3,4,'pooled']:
    part=list(maps.values()) if f=='pooled' else [maps[f]]
    err=np.concatenate([a['errors'] for a in part],axis=-1)
    olderr=np.concatenate([a['old'] for a in part],axis=-1)
    cnt=np.concatenate([a['mask'] for a in part])
    overlap=np.concatenate([a['paired'] for a in part])
    near=np.concatenate([a['near'] for a in part])
    for label,select in [('all',cnt>=0),('multi',cnt>=2),('weak',cnt<2),('zero',cnt==0),('one',cnt==1),('same',overlap),('same_multi',overlap&(cnt>=2)),('near',near<.1),('far',near>=1)]:
        if not select.any():continue
        selected=err[:,:,select]
        for source,errors in [('S8C',selected)]+([('S8B',olderr[:,:,select[overlap]])] if label.startswith('same') else []):
            for j,m in enumerate(methods):
                values=[]
                for i,seed in enumerate(seeds if j!=5 else ['fixed']):
                    stat=metrics(errors[j,i])
                    detail.append(dict(file=f,subset=label,source=source,method=m,seed=seed,n=int(select.sum()),**stat))
                    values.append(stat)
                row=dict(file=f,subset=label,source=source,method=m,n=int(select.sum()))
                for key in stat:
                    vec=[r[key] for r in values]
                    row[key]=np.mean(vec)
                    row[key+'_sd']=np.std(vec,ddof=1) if len(vec)>1 else ''
                summary.append(row)
            for j in [2,5,4,1]:
                for metric in ('MDE','P95'):
                    a=np.array([metrics(e)[metric] for e in errors[j]])
                    b=np.array([metrics(e)[metric] for e in errors[3]])
                    z=a-b
                    rec=dict(file=f,subset=label,source=source,reference=methods[j],metric=metric,n=int(select.sum()),
                         reference_m=a.mean(),D2_m=b.mean(),gain_m=z.mean(),gain_pct=100*z.mean()/a.mean(),wins=int(sum(z>0)))
                    comparison.append(rec)
                    for seed,delta in zip(seeds,z):paired.append(dict(file=f,subset=label,source=source,reference=methods[j],metric=metric,seed=seed,gain_m=delta))
    if f!='pooled':
        for row in summary:
            if row['file']==f and row['subset']=='all':
                sec=[t for t in tables if int(t['file'])==f and t['method']==row['method']]
                for key in ('TW','CT','KNN10','mirror','collapse','cos_residual'):
                    row[key]=np.mean([float(t[key]) for t in sec])
for row in comparison:
    if row['source']=='S8C' and row['subset'].startswith('same'):
        before=next(x for x in comparison if x['source']=='S8B' and all(x[k]==row[k] for k in ['file','subset','reference','metric']))
        if row['reference']==methods[-1]:assert abs(before['reference_m']-row['reference_m'])<1e-6
        series.append(dict(file=row['file'],subset=row['subset'],reference=row['reference'],metric=row['metric'],n=row['n'],
               old_gain=before['gain_m'],new_gain=row['gain_m'],retained_pct=100*row['gain_m']/before['gain_m'] if before['gain_m']>0 else '',
               old_D2=before['D2_m'],new_D2=row['D2_m'],old_ref=before['reference_m'],new_ref=row['reference_m']))
write_csv(root/'summary.csv',summary)
write_csv(root/'subsets.csv',detail)
write_csv(root/'gains.csv',comparison)
write_csv(root/'paired.csv',paired)
write_csv(root/'retention.csv',series)
for x in comparison:
    if x['metric']=='MDE' and x['subset']=='all' and x['reference'] in methods[2::3]:print(x,flush=True)
for x in series:
    if x['file']=='pooled' and x['metric']=='MDE' and x['reference'] in methods[2::3]:print(x,flush=True)
np.savez_compressed(root/'all_folds.npz',order=np.concatenate([u['xyz_idx'] for u in maps.values()]),xy=np.concatenate([u['xy'] for u in maps.values()],axis=2),
                  truth=np.vstack([u['truth'] for u in maps.values()]),methods=methods,seeds=seeds,ap_count=cnt,paired=overlap)
print('Complete',flush=True)
