"""Frozen S8C evaluation. Classical solver uses only AP metadata and M2 estimates."""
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

from scipy.spatial.distance import cdist
def structure(gt,y):
    n=len(gt); k=int(.05*n)
    tw=ct=hit=0
    for start in range(0,n,192):
        i=np.arange(start,min(start+192,n))
        ranks=[]
        top=[]
        for z in [gt,y]:
            dd=cdist(z[i],z)
            dd[np.arange(len(i)),i]=-1
            order=dd.argsort(axis=1)
            r=np.empty_like(order,dtype=np.int16)
            np.put_along_axis(r,order,np.arange(n,dtype=np.int16)[None],1)
            ranks.append(r)
            top.append(order[:,1:k+1])
        tw+=np.maximum(np.take_along_axis(ranks[0],top[1],1)-k,0).sum()
        ct+=np.maximum(np.take_along_axis(ranks[1],top[0],1)-k,0).sum()
        hit+=(np.take_along_axis(ranks[0],top[1][:,:10],1)<=10).sum()
    scale=2/(n*k*(2*n-3*k-1))
    return 1-scale*tw,1-scale*ct,hit/(10*n)
hist=np.load(old/'predictions.npz')
ref=np.load(old/'classical.npz')
def compute(f):
    global out
    out=root/f'cf{f:02d}'
    print('Starting',out,flush=True)
    while not (out/'trained.json').exists():
        if 'Traceback' in (here/'train.log').read_text():raise ValueError('training error')
        time.sleep(5)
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
    truth=np.load(Path(cfg['data_dir'])/'UE_pos.npy')[:,:2].astype('d')
    train=split['train']
    gt=truth[test]
    ts=split['timestamp_s']
    assert np.all(split['file_number'][train]!=f) and np.all(split['file_number'][test]==f)
    dt=cKDTree(ts[train,None]).query(ts[test,None])[0]
    dist=cKDTree(truth[train]).query(gt)[0]
    assert np.min(dt)>5
    index=np.where(split['file_number'][hist['index']]==f)[0]
    at=np.searchsorted(test,hist['index'][index])
    assert np.array_equal(test[at],hist['index'][index])
    np.testing.assert_allclose(fallback[at],ref['fallback'][index],atol=1e-6)
    perm=np.load(out/'shuffle_map.npz')
    assert np.array_equal(perm['destination'],train)
    assert not np.intersect1d(perm['source'],test).size
    for j in range(4):
        active=perm['quality'][:,j]
        for a in perm['source']:
            assert np.array_equal(np.sort(a[active,j]),train[active]) and np.all(a[active,j]!=train[active])
    ys=[];names=[];ss=[];scores=[]
    for m in methods:
        print('Evaluating',m,flush=True)
        for seed in seeds if m!=methods[-1] else ['fixed']:
            if seed=='fixed':pred=fallback
            else:
                folder=out/m/f'seed{seed}'
                z=np.load(folder/'prediction.npz')
                np.testing.assert_array_equal(z['index'],test)
                pred=z['xy']
                meta=read_json(folder/'train_status.json')
                assert meta['epochs_completed']==100 and not meta['nonfinite']
                assert meta['epoch1_triplets_sha256']==read_json(out/'D2'/f'seed{seed}'/'train_status.json')['epoch1_triplets_sha256']
                assert np.isin(meta['b2_reference_indices'],train).all()
                curve=list(csv.DictReader(open(folder/'loss.csv')))
                assert len(curve)==100
                for line in curve:
                    h=[float(u) for u in list(line.values())[3:]]
                    assert np.isfinite(h).all()
                    if m=='Geometry-only':assert h[1]==0 and abs(h[0]-5*h[4])<1e-5
            assert np.isfinite(pred).all() and pred.shape==gt.shape
            y=pred.astype('d')
            diff=np.linalg.norm(y-gt,axis=1)
            sv=np.linalg.svd(y-y.mean(0),compute_uv=False)/np.sqrt(len(y))
            tw,ct,overlap=structure(gt,y)
            det=np.linalg.det((y-y.mean(0)).T@(gt-gt.mean(0)))
            scores.append(dict(file=f,method=m,seed=seed,n=len(test),**position_scores(diff),TW=tw,CT=ct,KNN10=overlap,mirror=int(det<0),
                collapse=int(sv[0]<.25 or sv[1]/max(sv[0],1.e-10)<.01),cos_residual=float(abs(project(y@rotation.T)-q)[mask].mean())))
            ys.append(y);names.append(m);ss.append(str(seed))
    write_csv(out/'per_seed.csv',scores)
    np.savez_compressed(out/'scored.npz',xy=ys,truth=gt,method=names,seed=ss,index=test,qualified=counts,time_gap=dt,nearest_m=dist,paired=at)
    print('Evaluated',f,flush=True)
if __name__=='__main__':
    for f in (2,3,4):compute(f)

