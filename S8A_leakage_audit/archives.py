"""Index checks on all direct prediction files, and negative control on model selection."""
from audit import *
import collections
from scipy.spatial import cKDTree
val,test=v['validation'],v['test']
split={'validation':val,'test':test}
paths=[]
for family in ['S5B','S5C','S5D','S6B2','S6C','S7B1','S7B2','S7B3']:
    folder=next(here.parent.glob(family+'_*'))/'run01'
    for f in sorted(folder.rglob('prediction.npz')):
        with np.load(f) as data:
            idx=data['index']
            xy=data['xy']
        label=next((k for k,ix in split.items() if np.array_equal(ix,idx)),'unknown')
        paths.append(dict(stage=family,path=str(f.relative_to(here.parent)),part=label,n=len(idx),unique=len(set(idx)),
                          finite=bool(np.isfinite(xy).all()),shape=str(xy.shape)))
table('all_predictions',paths)
print(collections.Counter((r['stage'],r['part']) for r in paths),flush=True)
raw=np.load(Path(cfg['data_dir'])/'UE_pos.npy')[:,:2].astype('f')
new=raw[permute(v['train'],val)]
metric=[]
for row in rows(cr/'scan_results.csv'):
    z=np.load(row['chart'])
    np.testing.assert_array_equal(z['index'],val)
    j=z['views'].tolist().index(row['level'])
    xy=z['xy'][j]
    assert np.isfinite(xy).all()
    before,after=(np.linalg.norm(xy-pos[val],axis=1) for pos in (raw,new))
    assert abs(float(before.mean())-float(row['MDE']))<1e-5
    metric.append(dict(method=row['method'],weight=row['weight'],seed=row['seed'],level=row['level'],
           MDE=float(before.mean()),shuffled_MDE=float(after.mean()),P95=float(np.percentile(before,95)),shuffled_P95=float(np.percentile(after,95))))
table('validation_control',metric)
grid=[]
for r in rows(cr/'validation_grid.csv'):
    part=[z for z in metric if z['method']==r['method'] and float(z['weight'])==float(r['weight'])]
    assert len(part)==21
    grid.append(dict(method=r['method'],weight=r['weight'],**{key:np.mean([z[key] for z in part]) for key in ['MDE','P95','shuffled_MDE','shuffled_P95']}))
table('validation_macro',grid)
print(grid,flush=True)
obs=np.load(Path(cfg['s5a_dir'])/'run01/observations.npz')
levels=next(here.parent.glob('S7A_*'))
a=np.load(levels/'run01/direction_observations.npz')
t=np.load(cr/'inputs/H.npy',mmap_mode='r')
q=np.load(cr/'inputs/paired.npz')
ix=v['original_train']
nt=v['timestamp_s']
dt=np.array([min(abs(nt[ix[v['file_number'][ix]==v['file_number'][i]]]-nt[i])) for i in test])
nn=cKDTree(raw[ix]).query(raw[test])[1]
sid=ix[nn]
dist=np.linalg.norm(raw[sid]-raw[test],axis=1)
same=np.array([np.linalg.norm(raw[ix[v['file_number'][ix]==v['file_number'][i]]]-raw[i],axis=1).min() for i in test])
report=dict(exact_position=int(sum(dist==0)),same_file_dist_m=np.quantile(same,[0,.5,.95,1]).tolist(),same_file_01m=int(sum(same<.1)),test_dist_quantiles=np.quantile(dist,[0,.5,.95,1]).tolist(),nearest_same_file=int((v['file_number'][test]==v['file_number'][sid]).sum()),
  nearest_same_file_time_s=np.quantile(dt,[0,.5,.95,1]).tolist(),same_file_5s=int(sum(dt<=5)),same_file_1s=int(sum(dt<=1)),
  scan_file_counts={str(f):[int(sum(v['file_number'][ii]==f)) for ii in [v['train'],val,test]] for f in np.unique(v['file_number'])},
  original_m2_local_max=float(abs(obs['q_h']-v['q'][0]).max()),split_by_source={})
for f in sorted(here.parent.glob('S*/run01/*split*indices.npz')):
    with np.load(f) as z:
        report['split_by_source'][str(f.relative_to(here.parent))]={k:bool(np.array_equal(z[k],v[k])) for k in z.files if k in v}
for key in ['train','validation','test']:
    for view in range(1,6):
        idx=v[key]
        assert np.all(np.any(t[view,idx]!=t[0,idx],axis=(1,2)))
for stage,fit in [('scan',v['train']),('formal',ix)]:
    codes=multi.schedule(SimpleNamespace(cache=dict.fromkeys(multi.seeds)),fit)
    saved=rows(cr/(stage+'_exposure.csv'))
    for j,r in enumerate(saved):
        assert digest(codes[:,j])==r['schedule_sha256']
    assert np.all((codes%11>0)&(codes%11<11))
    assert not np.intersect1d(fit,test).size
    if stage=='scan':assert not np.intersect1d(fit,val).size
    report[stage]=dict(shape=list(codes.shape),hash=digest(codes),slots=np.unique(codes%11).tolist(),
                       test_overlap=int(len(np.intersect1d(fit,test))),validation_overlap=int(len(np.intersect1d(fit,val))))
write('sources',report)
print('Archive check complete')
