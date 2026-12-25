"""Frozen S8B evaluation. Classical solver uses only AP metadata and M2 estimates."""
from experiment import *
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
methods=['B1','P2','Geometry-only','D2','D2-Shuffle','Classical AoA']
def project(y):
    delta=np.concatenate([y[...,None,:]-ap[:,:2],np.broadcast_to(cfg['height_m']-ap[:,2],(*y.shape[:-1],4))[...,None]],axis=-1)
    return (delta*axes).sum(-1)/(np.linalg.norm(delta,axis=-1)+1.e-8)
def solve(w):
    # Search the pre-existing S5-A world rectangle without a position label.
    x,y=[np.arange(a+.05,b,.10) for a,b in bounds]
    grid=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    basis=project(grid)
    G=np.concatenate((basis**2,basis),axis=1).T
    coarse=[]
    for j in range(0,len(q),96):
        cost=np.concatenate([w[j:j+96],-2*w[j:j+96]*q[j:j+96]],axis=1)@G
        coarse.append(grid[cost.argmin(1)])
    best=np.vstack(coarse)
    for step in (.05,.025,.0125,.00625,.003125,.0015625):
        dx=np.stack(np.meshgrid([-step,0,step],[-step,0,step]),axis=-1).reshape(-1,2)
        pts=np.clip(best[:,None]+dx,bounds[:,0],bounds[:,1])
        e=((project(pts)-q[:,None])**2*w[:,None]).sum(2)
        best=pts[np.arange(len(q)),e.argmin(1)]
    return best@rotation
# No-AP and one-AP samples have no unique 2D solution. Provide explicit all-four-AP fallback.
unfiltered=solve(np.ones_like(q))
high=solve(mask)
valid=counts>=2
high[~valid]=np.nan
fallback=np.where(valid[:,None],high,unfiltered)
np.savez_compressed(out/'classical.npz',index=test,qualified=counts,strict=high,all_four=unfiltered,fallback=fallback)
while not (out/'trained.json').exists():
    if 'Traceback' in (here/'train.log').read_text():raise RuntimeError('training error; inspect train.log')
    time.sleep(5)
truth=np.load(Path(cfg['data_dir'])/'UE_pos.npy')[test,:2].astype('f')
truth_knn=nearest_ten(truth)
metrics=[];groups=[];records=[];loss=[];coords={};shuffles=[]
perm=np.load(out/'shuffle_map.npz')
for t0,seed in enumerate(seeds):
    idx=perm['source'][t0]
    ids=perm['destination']
    for j in range(4):
        ok=perm['quality'][:,j]
        donors=idx[ok,j]
        np.testing.assert_array_equal(np.sort(donors),ids[ok])
        assert not np.any(donors==ids[ok])
        values=obs['q_h'][:,j]
        shuffles.append(dict(seed=seed,ap=j,N=int(ok.sum()),same_source=int((donors==ids[ok]).sum()),
                  correlation=float(np.corrcoef(values[donors],values[ids[ok]])[0,1])))
write_csv(out/'permutation.csv',shuffles)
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
    if m in ('B1','P2','D2'):
        hist=read_json(path(m,seed)/'test_base.json')
        for k in ['TW','CT','KS','RD','KNN10','MDE','P95']:
            if hist[k] is not None:assert abs(row[k]-hist[k])<1e-4,(m,k,row[k],hist[k])
def run():
    for m in methods:
        print('Scoring',m,flush=True)
        if m=='Classical AoA':
            coords[m]=fallback[None]
            score(m,'fixed',fallback)
            continue
        curves=[]
        for seed in seeds:
            p=path(m,seed)
            with np.load(p/'prediction.npz') as a:
                np.testing.assert_array_equal(a['index'],test)
                y=a['xy'].astype('f')
            curves.append(y)
            score(m,seed,y)
            with open(p/'loss.csv') as f:
                hist=list(csv.DictReader(f))
            assert len(hist)==100
            for r in hist:
                loss.append(dict(method=m,seed=seed,**r))
                assert np.isfinite(float(r['total']))
                if m=='Geometry-only':assert float(r['triplet'])==0 and abs(float(r['total'])-5*float(r['h']))<1e-5
        coords[m]=np.stack(curves)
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
    classical=[]
    for label,xy,ok in [('Q1-2+',high,valid),('All4',unfiltered,counts>=0),('Fallback',fallback,counts>=0),('All4-on-2+',unfiltered,valid)]:
        classical.append(dict(rule=label,records=int(ok.sum()),coverage=float(ok.mean()),**position_scores(np.linalg.norm(xy[ok]-truth[ok],axis=1))))
    write_csv(out/'classical.csv',classical)
    paired=[];delta=[]
    for left,right in [('D2','Geometry-only'),('D2','D2-Shuffle'),('D2','P2'),('D2','Classical AoA'),('Geometry-only','Classical AoA'),
                       ('Geometry-only','D2-Shuffle'),('D2','B1'),('D2-Shuffle','B1')]:
        for subset in ['all','multi','weak']:
            a,b=[np.array([[i[k] for k in ('MDE','P95')] for i in groups if i['method']==m and i['subset']==subset]) for m in [left,right]]
            for k in ['MDE','P95','TW','CT','KS','RD','KNN10']:
                if k in ('MDE','P95'):
                    if 'B1' in [left,right]:continue
                    j=['MDE','P95'].index(k)
                    z=a[:,j]-b[:,j]
                else:
                    if subset!='all':continue
                    x,y=[np.asarray([r[k] for r in metrics if r['method']==m]) for m in [left,right]]
                    z=x-y
                for seed,num in zip(seeds,z):paired.append(dict(a=left,b=right,subset=subset,metric=k,seed=seed,diff=num))
                mu=z.mean();sd=z.std(ddof=1);ci=sd*t.ppf(.975,len(z)-1)/np.sqrt(len(z))
                delta.append(dict(a=left,b=right,subset=subset,metric=k,mean=mu,sd=sd,lo=mu-ci,hi=mu+ci,negative=int(sum(z<0)),positive=int(sum(z>0))))
    write_csv(out/'delta_per_seed.csv',paired)
    write_csv(out/'delta.csv',delta)
    write_json(out/'checks.json',dict(n=len(test),unique=len(set(test)),qualified=np.bincount(counts,minlength=5).tolist(),
                   predictions=len(metrics),histories=len(loss),net_outputs_finite=True,min_sources=2,coordinate_alignment=False))
    print('Finished',flush=True)
if __name__=='__main__':run()
