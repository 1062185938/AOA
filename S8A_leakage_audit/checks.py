from audit import *
from types import SimpleNamespace
from scipy.spatial import cKDTree
from torch.nn.functional import triplet_margin_loss
torch.set_num_threads(2)
d=data('original')
try:
    data('one_copy')
except AssertionError as e:
    guard=str(e)[:320]
else:raise RuntimeError('single-copy mismatch was accepted')
b=data('shuffle')
perm=permute(d.fit_scan,d.val)
np.testing.assert_array_equal(d.gt[perm],b.gt)
split=dict(train=d.fit_scan,validation=d.val,test=d.test,original_train=d.fit_full)
for path in (base/'run01/split_indices.npz',cr/'split_indices.npz',next(here.parent.glob('S6C_*'))/'run01/split_indices.npz',next(here.parent.glob('S7B2_*'))/'run01/homogeneous/split_indices.npz'):
    for key,arr in s.read_npz(path).items():
        if key in v: np.testing.assert_array_equal(arr,v[key])
for key,ids in split.items():np.testing.assert_array_equal(v[key],ids)
assert np.array_equal(np.sort(np.r_[d.fit_full,d.test]),np.arange(16681))
assert np.array_equal(np.sort(np.r_[d.fit_scan,d.val]),d.fit_full)
def unique(x):
    z=np.ascontiguousarray(x.reshape(len(x),-1))
    return np.unique(z.view(np.dtype((np.void,z.strides[0]))),return_inverse=True)[1].reshape(-1)
features=np.load(cr/'inputs/H.npy',mmap_mode='r')
keys={'file_raw':np.c_[v['file_number'],v['raw_index']],'time':v['timestamp_s'],'stride':v['stride5_index'],
      'S5B_feature':d.x_cpu.numpy(),'Local_feature':multi.FeatureExtractor('abs').feature_extract(torch.from_numpy(features[0].copy()),4).numpy(),
      'local_CIR':features[0],'S5B_CIR':np.load(Path(cfg['data_dir'])/'H.npy')}
ds=[]
for name,x in keys.items():
    u=unique(x)
    ds.append(dict(key=name,duplicates=len(u)-len(np.unique(u)),**{k:len(ix)-len(np.unique(u[ix])) for k,ix in split.items()},
                  train_val=len(np.intersect1d(u[d.fit_scan],u[d.val])),train_test=len(np.intersect1d(u[d.fit_scan],u[d.test])),
                  val_test=len(np.intersect1d(u[d.val],u[d.test]))))
table('duplicate',ds)
def neighbors(src,dest):
    gaps=[]
    for f in np.unique(v['file_number']):
        a=src[v['file_number'][src]==f]
        z=dest[v['file_number'][dest]==f]
        gaps.extend(cKDTree(v['timestamp_s'][a,None]).query(v['timestamp_s'][z,None])[0])
    dist=cKDTree(d.gt[src]).query(d.gt[dest])[0]
    return dict(n=len(dest),time_median_s=float(np.median(gaps)),within_1s=int(np.sum(np.array(gaps)<1)),
                median_m=float(np.median(dist)),within_01m=int((dist<.1).sum()),within_1m=int((dist<1).sum()))
vt=v['validation_triplets']
np.testing.assert_array_equal(vt,d.val[d.val_triplets])
assert np.isin(vt,d.val).all()
for key in ('train','validation','test'):
    assert set(v['group'][v[key]])=={key if key!='train' else 'train0'}
assert not features[6:11,d.test].any()
levels=next(here.parent.glob('S7A_*'))
a=np.load(levels/'run01/direction_observations.npz')
np.testing.assert_array_equal(a['train'],d.fit_scan)
ind=[list(a['conditions']).index(x) for x in ['snr5','snr0']]
g=s.read_json(cr/'inputs/complete.json')['threshold']
calc=[float(np.quantile(a[k][ind][:,d.fit_scan],q,method='higher')) for k,q in [('mean_r_sub',.25),('r_pair',.50)]]
assert calc==[g['R_sub'],g['R_pair']]
obs=d.obs
gate=(obs['h_quality']>=.90)&(obs['h_r_pair']>=.80)&(obs['ap_snr']>=10)
np.testing.assert_array_equal(gate,obs['h_pass'])
truth=s.read_npz(Path(cfg['s5a_dir'])/'run01/truth_eval.npz')
write('split',dict(counts={k:len(vv) for k,vv in split.items()},test_hash=digest(d.test),validation_triplets=len(vt),
     test_neighbors=neighbors(d.fit_full,d.test),val_neighbors=neighbors(d.fit_scan,d.val),gate=g,
     recomputed_train=calc,height=d.geometry.height,ue_z_range=np.percentile(truth['ue_xyz_m'][:,2],[0,50,100]).tolist(),
     test_files={str(f):int(sum(v['file_number'][d.test]==f)) for f in np.unique(v['file_number'])},single_copy=guard,
     changed={key:int(np.any(d.gt[ix]!=b.gt[ix],1).sum()) for key,ix in split.items()}))
print('split finished')
def check_scores():
    items=[]
    def record(m,seed,level,path,idx,xy,mask,ref):
        np.testing.assert_array_equal(d.test,idx)
        assert xy.shape==(3336,2) and np.isfinite(xy).all()
        err=np.linalg.norm(xy-d.gt[idx],axis=1)
        zero=~mask[idx].any(1) if mask is not None else np.zeros(len(idx),bool)
        items.append(dict(method=m,seed=seed,level=level,N=len(idx),unique=len(set(idx)),no_ap=int(sum(zero)) if mask is not None else '',
                   no_ap_mde=float(err[zero].mean()) if zero.any() else '',MDE=float(err.mean()),P95=float(np.percentile(err,95)),
                   delta_mde=float(err.mean()-float(ref['MDE'])),delta_p95=float(np.percentile(err,95)-float(ref['P95'])),path=str(path)))
    for r in rows(base/'run01/per_seed_scores.csv'):
        if r['method']!='D2':continue
        path=d2/('seed'+r['seed'])/'prediction.npz'
        z=np.load(path)
        record('D2',r['seed'],'original',path,z['index'],z['xy'],gate,r)
    scores={(r['method'],r['seed'],r['level']):r for r in rows(cr/'per_seed_metrics.csv')}
    for r in rows(cr/'formal_final.csv'):
        path=Path(r['chart'])
        z=np.load(path)
        for j,level in enumerate(z['views']):
            record(r['method'],r['seed'],level,path,z['index'],z['xy'][j],v['w'][j] if j<6 else np.load(out/'independent_mask.npy'),scores[r['method'],r['seed'],level])
    table('coverage',items)
check_scores()
print('coverage finished')
results=[]
def compare(name,x,y):
    if isinstance(x,torch.Tensor):
        x,y=x.detach().cpu().numpy(),y.detach().cpu().numpy()
    ok=np.array_equal(x,y)
    results.append(dict(key=name,shape=str(x.shape),exact=bool(ok),diff=int(np.count_nonzero(x!=y)),
                        max_abs=float(abs(x.astype(float)-y.astype(float)).max()),original=digest(x),shuffled=digest(y)))
    assert ok,name
for k,f in [('features',lambda z:z.x_cpu),('cos',lambda z:z.targets['cos']),('Q1',lambda z:z.weights['Q1']),
            ('validation_triplets',lambda z:z.val_triplets),('time',lambda z:z.timestamp),('AP',lambda z:z.geometry.centers),
            ('axes',lambda z:z.geometry.axes)]:
    compare(k,f(d),f(b))
def test_model(z,folder,ids,x):
    model=s.load_model(z,folder)
    return s.inference(SimpleNamespace(x_cpu=x.cpu()),model,ids)
for seed in range(10,20):
    p=d2/f'seed{seed}'
    y=test_model(d,p,d.test,d.x)
    compare('D2_fixed_'+str(seed),y,test_model(b,p,b.test,b.x))
    if seed==10:
        original=y
        val=test_model(d,p,d.val,d.x)
        write('control',dict(validation_original=float(np.linalg.norm(val-d.gt[d.val],axis=1).mean()),
              validation_shuffled=float(np.linalg.norm(val-b.gt[b.val],axis=1).mean()),
              max_gap_to_archive=float(abs(y-np.load(p/'prediction.npz')['xy']).max())))
for row in rows(cr/'formal_final.csv'):
    reloaded=np.load(row['chart'])
    ids=np.arange(len(d.test))
    for j,slot in enumerate([0,1,2,3,4,5,11]):
        xx=multi.FeatureExtractor('abs').feature_extract(torch.from_numpy(features[slot,d.test]),4)
        yy=multi.FeatureExtractor('abs').feature_extract(torch.from_numpy(features[slot,b.test]),4)
        a0=test_model(d,Path(row['train_dir']),ids,xx)
        b0=test_model(b,Path(row['train_dir']),ids,yy)
        np.testing.assert_allclose(a0,reloaded['xy'][j],rtol=0,atol=2e-5)
        compare(row['method']+'_fixed_'+row['seed']+'_'+str(j),a0,b0)
print('models finished')
# Static differentiation only. No optimizer or parameter updates.
def diagnostic(z,r,aug,codes,batch,kind):
    p=d2/'seed10' if kind=='D2' else Path(next(row['train_dir'] for row in rows(cr/'formal_final.csv') if row['method']=='C3' and row['seed']=='10'))
    net=s.load_model(z,p).network.eval()
    n,m=map(int,r.counts[batch])
    ids=r.index[batch,:n].astype(int)
    i=z.fit_full[ids]
    if kind=='D2':
        x=net(z.x[i])
        q,w=z.targets['cos'][i,:,0],z.weights['Q1'][i,:,0]
        con=x.new_tensor(0.)
    else:
        feat,tgt,weight=aug
        code=codes[batch//r.steps,0,ids]
        idx=code%11
        clean,noisy=net(torch.cat([feat[0,ids],feat[idx,ids]])).chunk(2)
        chosen=code>=11
        x=torch.where(torch.as_tensor(chosen[:,None],device=z.device),clean,noisy)
        sel=np.where(chosen,0,idx)
        q,w=tgt[sel,ids,:,0],weight[sel,ids,:,0]
        con=(noisy-clean.detach()).square().sum(-1).mean()
    a,p,n=r.mapped[batch,:m].astype(int).T
    lt=triplet_margin_loss(x[a],x[p],x[n],margin=cfg['triplet_margin'])
    residual=z.geometry.project(x)[:,:,0]-q
    lh=(residual.square()*w).sum()/(w.sum()+1e-8)
    ramp=np.clip((batch//r.steps+1-multi.cfg['warmup_epochs'])/multi.cfg['ramp_epochs'],0,1)
    total=lt+5*lh+float(ramp)*.1*con
    grad=torch.cat([t.flatten() for t in torch.autograd.grad(total,tuple(net.parameters()))])
    return x.detach(),torch.stack([lt,lh,con,total]).detach(),grad
def fixed(z):
    z.x_cpu=multi.FeatureExtractor('abs').feature_extract(torch.from_numpy(features[0].copy()),4)
    viewset=s.read_npz(out/'recomputed/paired.npz')
    z.x_cpu=multi.FeatureExtractor('abs').feature_extract(torch.from_numpy(np.load(out/'recomputed/H.npy',mmap_mode='r')[0].copy()),4)
    aug=multi.views(z,z.fit_full,np.load(out/'recomputed/H.npy',mmap_mode='r'),viewset)
    codes=multi.schedule(SimpleNamespace(cache=dict.fromkeys(multi.seeds)),z.fit_full)
    return aug,codes
au,code=fixed(d)
bu,code_b=fixed(b)
for name,l,r in zip(['views_x','views_q','views_w','schedule'],(*au,code),(*bu,code_b)):compare(name,l,r)
r=build_seed(d,d.sets['formal'],10,100)
for method in ['D2','C3']:
    for k in [0,133,30*r.steps,100*r.steps-1]:
        orig=diagnostic(d,r,au,code,k,method)
        shuf=diagnostic(b,r,bu,code_b,k,method)
        for label,x,y in zip(['xy','loss','gradient'],orig,shuf):compare(f'{method}_{k}_{label}',x,y)
table('invariance',results)
print('Complete',len(results))
