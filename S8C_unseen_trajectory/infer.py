"""Only CSI, SNR, channel calibration, timestamps and frozen weights. No new GT parsing."""
from setup import *
import torch
os.chdir(B)
sys.path.insert(0,str(B))
from train_s5b import load_model,inference
from train_s5b import FeatureExtractor
from types import SimpleNamespace
S=A
geo=read(S/'geometry_s1_snapshot.json')
rotation=np.asarray(read(S/'run01/alignment.json')['legacy_rotation'])
bounds=np.asarray(read(S/'run01/grid_definition.json')['grid_bounds_m'])
ap=np.array([a['center_m'] for a in geo['aps']])
axes=np.array([a['right'] for a in geo['aps']])
axes/=np.linalg.norm(axes,axis=1,keepdims=True)


    
def classical(q,mask):
    counts=mask.sum(1)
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

    return fallback,high,unfiltered
def input_data(t):
    x=FeatureExtractor('abs').feature_extract(torch.from_numpy(t),4)
    assert x.shape==(len(t),416) and torch.isfinite(x).all()
    return x
def freeze():
    locked=records(out/'frozen_registry.csv')
    idx=part()['test']
    train=part()['original_train']
    assert len(train)==13345 and len(idx)==3336
    known=loadz(old/'predictions.npz')
    np.testing.assert_array_equal(known['index'],idx)
    data=SimpleNamespace(cfg=cfg,device=torch.device('cpu'),ap=np.load(prepared/'AP_pos.npy')[:,:2].astype('f'))
    y=loadz(out/'features.npz')
    n=len(y['time_s'])
    assert not (out/'labels.npz').exists()
    history={'Global':input_data(np.load(prepared/'H.npy',mmap_mode='r')[idx]),'Local':input_data(np.load(C/'run01/inputs/H.npy',mmap_mode='r')[0,idx])}
    new={'Global':input_data(y['global_cir']),'Local':input_data(y['local'])}
    model_names=[];model_seeds=[];views=[];xy=[];checked=[]
    for r in locked:
        m,s,view=r['method'],int(r['seed']),r['preprocess']
        d=root/r['folder']
        assert sha(d/'model.pth')==r['sha256']
        model=load_model(data,d)
        model.network.eval()
        with torch.inference_mode():
            data.x_cpu=history[view]
            prev=inference(data,model,np.arange(len(idx)))
            data.x_cpu=new[view]
            pred=inference(data,model,np.arange(n))
        if m.startswith('S7-C'):
            arc=loadz(C/f"run01/charts/formal/{d.parent.name}/seed{s}.npz")
            key='measured'
            ref=arc['xy'][list(arc['views']).index(key)]
        else:
            arc=loadz(d/'prediction.npz')
            ref=arc['xy']
        np.testing.assert_array_equal(idx,arc['index'])
        gap=float(np.max(np.abs(prev-ref)))
        assert gap<3e-5,(m,gap)
        if m in ('P2','Geometry-only','D2'):
            np.testing.assert_array_equal(known['xy'][(known['method']==m)&(known['seed']==str(s))][0],ref)
        assert pred.shape==(n,2) and np.isfinite(pred).all()
        model_names.append(m);model_seeds.append(str(s));views.append(view);xy.append(pred)
        checked.append(dict(**r,history_max_abs_m=gap,new_records=n,new_prediction_hash=hashlib.sha256(pred.tobytes()).hexdigest()))
        print(m,s,view,gap,flush=True)
    raw,strict,all4=classical(y['q'].astype('d'),y['gate'].astype(bool))
    assert np.isfinite(raw).all()
    orig=np.load(old/'classical.npz')
    q0=np.load(A/'run01/observations.npz')
    rep=classical(q0['q_h'][idx].astype('d'),q0['h_pass'][idx].astype(bool))[0]
    np.testing.assert_allclose(rep,orig['fallback'],atol=1e-6,rtol=0)
    write('classical_check',dict(max_gap=float(abs(rep-orig['fallback']).max()),minimum=2,rule='S8-B AP fallback, no position labels',bounds=bounds.tolist()))
    model_names.append('Classical AoA');model_seeds.append('fixed');views.append('Global');xy.append(raw)
    table('verification',checked)
    np.savez_compressed(out/'predictions.npz',xy=np.stack(xy),method=model_names,seed=model_seeds,view=views,
           file_number=y['file_number'],raw_index=y['raw_index'],time_s=y['time_s'],kept_index=y['kept_index'],strict=strict,full=all4)
    write('freeze',dict(methods=list(dict.fromkeys(model_names)),networks=len(checked),samples=n,total=len(xy)*n,max_gap=max(r['history_max_abs_m'] for r in checked),
         sha256=sha(out/'predictions.npz'),features=sha(out/'features.npz'),before_truth=True,no_optimization=True))
    print('Predictions sealed',n,len(xy),flush=True)
if __name__=='__main__':freeze()
