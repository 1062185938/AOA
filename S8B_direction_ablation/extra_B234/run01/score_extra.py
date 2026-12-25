"""Frozen S8B+ evaluation. Classical solver uses only AP metadata and M2 estimates."""
from baselines import *
from evaluate_s5b import evaluate_cc,nearest_ten,position_scores
from scipy.stats import t
from collections import defaultdict
import csv
from scipy.spatial import cKDTree
S=Path(cfg['s5a_dir'])
geo=read_json(S/'geometry_s1_snapshot.json')
rotation=np.asarray(read_json(S/'run01/alignment.json')['legacy_rotation'])
bounds=np.asarray(read_json(S/'run01/grid_definition.json')['grid_bounds_m'])
ap=np.array([a['center_m'] for a in geo['aps']])
axes=np.array([a['right'] for a in geo['aps']])
axes/=np.linalg.norm(axes,axis=1,keepdims=True)
split=np.load(out/'split_indices.npz')
test=split['test']
obs=np.load(S/'run01/observations.npz')
q=obs['q_h'][test].astype('d')
mask=obs['h_pass'][test].astype(bool)
counts=mask.sum(1)
methods=['B1','B2','B3','B4','P2','Geometry-only','D2','D2-Shuffle','Classical AoA']
def project(y):
    delta=np.concatenate([y[...,None,:]-ap[:,:2],np.broadcast_to(cfg['height_m']-ap[:,2],(*y.shape[:-1],4))[...,None]],axis=-1)
    return (delta*axes).sum(-1)/(np.linalg.norm(delta,axis=-1)+1.e-8)
while not (out/'locked.json').exists():
    if 'Traceback' in (here/'train.log').read_text():raise RuntimeError('Check training')
    time.sleep(3)
valid=counts>=2
archive=np.load(prior/'predictions.npz')
np.testing.assert_array_equal(test,archive['index'])
truth=np.load(Path(cfg['data_dir'])/'UE_pos.npy')[test,:2].astype('f')
truth_knn=nearest_ten(truth)
metrics=[];groups=[];records=[];loss=[];coords={};shuffles=[]
def score(m,seed,y):
    assert np.isfinite(y).all() and y.shape==truth.shape
    # B1 and the shuffled arm have no identified absolute frame.
    diff=np.linalg.norm(y-truth,axis=1)
    sv=np.linalg.svd(y-y.mean(0),compute_uv=False)/np.sqrt(len(y))
    det=np.linalg.det((y-y.mean(0)).T@(truth-truth.mean(0)))
    tw,ct=evaluate_cc(truth,y,'TW-CT')
    ks,rd=evaluate_cc(truth,y,'KS-RD')
    overlap=(truth_knn[:,:,None]==nearest_ten(y)[:,None,:]).any(-1).mean()
    residual=project(y@rotation.T)-q
    row=dict(method=m,seed=seed,N=len(y),**position_scores(diff),TW=float(tw),CT=float(ct),KS=float(ks),RD=float(rd),KNN10=float(overlap),
             mirror=int(det<0),collapse=int(sv[0]<.25 or sv[1]/max(sv[0],1.e-10)<.01),
             R_cos=float(abs(residual[mask]).mean()),long_std=float(sv[0]),short_std=float(sv[1]))
    metrics.append(row)
    for category,keep in [('all',counts>=0),('multi',valid),('weak',~valid)]+[(str(j),counts==j) for j in range(5)]:
        if keep.any():groups.append(dict(method=m,seed=seed,subset=category,n=int(sum(keep)),**position_scores(diff[keep])))
def rows(file):
    with open(file) as f:return list(csv.DictReader(f))
old=rows(prior/'per_seed.csv')
oldgroups=rows(prior/'groups.csv')
for m in methods:
    if m not in ('B2','B3','B4'):
        ids=np.where(archive['method']==m)[0]
        coords[m]=archive['xy'][ids]
        assert len(ids)==(1 if m=='Classical AoA' else 10)
        assert (archive['seed'][ids].astype(str)==np.array([str(i) for i in seeds] if len(ids)>1 else ['fixed'])).all()
        for coll,tab in [(metrics,old),(groups,oldgroups)]:
            for record in tab:
                if record['method']!=m:continue
                coll.append({k:(v if k in ('method','subset') or v=='fixed' else int(v) if k in ('seed','n','N','mirror','collapse') else float(v)) for k,v in record.items()})
        continue
    arr=[]
    for seed in seeds:
        p=path(m,seed)
        z=np.load(p/'prediction.npz')
        np.testing.assert_array_equal(z['index'],test)
        arr.append(z['xy'])
        score(m,seed,z['xy'])
        if m=='B2':
            hist=read_json(baseline(seed)/'test_b2.json')
            for k in ['TW','CT','KS','RD','MDE','P95']:
                assert abs(metrics[-1][k]-hist[k])<1e-4,(m,k)
        else:
            losses=rows(p/'loss.csv')
            assert len(losses)==100
            for r in losses:
                assert abs(float(r['total'])-float(r['coordinate'])-float(r['triplet']))<1e-5
                if m=='B4':assert float(r['triplet'])==0
                loss.append(dict(method=m,seed=seed,**r))
    coords[m]=np.stack(arr)
    print(m,'complete',flush=True)
assert len(metrics)==81 and len(loss)==2000
write_csv(out/'training_loss.csv',loss)
write_csv(out/'per_seed.csv',metrics)
write_csv(out/'groups.csv',groups)
summary=[]
for m in methods:
    block=[r for r in metrics if r['method']==m]
    rec=dict(method=m,runs=len(block),mirrors=sum(r['mirror'] for r in block),collapses=sum(r['collapse'] for r in block))
    for k in list(block[0])[3:]:
        x=np.array([r[k] for r in block])
        rec[k+'_mean']=x.mean()
        rec[k+'_sd']=x.std(ddof=1) if len(x)>1 else ''
    summary.append(rec)
    print(m,rec['MDE_mean'],rec['P95_mean'],rec['TW_mean'],rec['mirrors'],flush=True)
write_csv(out/'summary.csv',summary)
pred=np.concatenate(list(coords.values()))
err=np.linalg.norm(pred-truth,axis=2)
np.savez_compressed(out/'predictions.npz',xy=pred,error=err,method=[r['method'] for r in metrics],seed=[str(r['seed']) for r in metrics],
                    truth=truth,index=test,file_number=split['file_number'][test],raw_index=split['raw_index'][test],timestamp=split['timestamp_s'][test],n_ap=counts)

paired=[]
diffs=[]
for b in ['B2','B3','B4']:
    for sub in ['all','multi','weak']+list('01234'):
        for k in ['MDE','P95','RMSE','lt_1m','TW','CT','KS','RD','KNN10']:
            if k not in ['MDE','P95','RMSE','lt_1m'] and sub!='all':continue
            def val(m):
                a=metrics if sub=='all' else groups
                return np.array([float(next(r[k] for r in a if r['method']==m and r['seed']==seed and (sub=='all' or r['subset']==sub))) for seed in seeds])
            xx=val('D2')-val(b)
            ci=t.ppf(.975,9)*xx.std(ddof=1)/np.sqrt(10)
            diffs.append(dict(a='D2',b=b,subset=sub,metric=k,mean=xx.mean(),sd=xx.std(ddof=1),lo=xx.mean()-ci,hi=xx.mean()+ci,negative=int((xx<0).sum()),positive=int((xx>0).sum())))
            for seed,num in zip(seeds,xx):
                paired.append(dict(a='D2',b=b,subset=sub,metric=k,seed=seed,diff=num))
write_csv(out/'delta.csv',diffs)
write_csv(out/'delta_per_seed.csv',paired)
write_json(out/'checks.json',dict(methods=methods,models=80,records=len(test),new_models=20,alignment='B2 uses 10 training labels only',B3_reference_count=30,all_finite=bool(np.isfinite(pred).all())))
print('Scoring complete')
