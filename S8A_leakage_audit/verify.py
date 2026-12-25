"""Final evidence cross-checks. Frozen outputs only."""
from audit import *

stage6d=next(here.parent.glob('S6D_*'))/'run01'
z=np.load(stage6d/'test_predictions.npz')
np.testing.assert_array_equal(z['test'],v['test'])
real=np.load(Path(cfg['data_dir'])/'UE_pos.npy')
test=v['test']
xy=real[test,:2].astype(np.float32)
assert np.isfinite(z['xy']).all()
err=np.linalg.norm(z['xy']-xy,axis=-1)
assert err.shape[-1]==3336
gap=float(np.max(abs(err-z['error_m'])))
assert gap<1.e-4
pos=real[:,:2]
fit=v['original_train']
dt=v['timestamp_s']
arr=[]
for s_ix,i in enumerate(test):
    ix=fit[v['file_number'][fit]==v['file_number'][i]]
    j=ix[np.argmin(abs(dt[ix]-dt[i]))]
    k=ix[np.argmin(np.linalg.norm(pos[ix]-pos[i],axis=1))]
    arr.append(dict(index=int(i),file=int(v['file_number'][i]),raw=int(v['raw_index'][i]),time_neighbor=int(j),
             dt=float(abs(dt[j]-dt[i])),time_neighbor_m=float(np.linalg.norm(pos[j]-pos[i])),space_neighbor=int(k),
             distance=float(np.linalg.norm(pos[k]-pos[i])),space_neighbor_s=float(abs(dt[k]-dt[i]))))
table('neighbors',arr)
time_dist=np.array([r['time_neighbor_m'] for r in arr])
# Direction is never re-estimated from this table. Ground truth is used only for this distance check.
dt_check={}
for key in ['train','validation','original_train','test']:
    ii=v[key]
    dt_check[key]=[len(ii),int(sum(np.diff(dt[ii])<=0))]
mask=np.load(out/'independent_mask.npy')
mom=np.load(out/'recomputed/paired.npz')
assert np.array_equal(mom['q'],v['q']) and np.array_equal(mom['w'],v['w'])
obs=np.load(Path(cfg['s5a_dir'])/'run01/observations.npz')
ref=next(here.parent.glob('S5D_*'))/'run01/local'
loc=np.load(ref/'horizontal.npz')
cache=np.load(cr/'inputs/H.npy',mmap_mode='r')
measured=np.load(ref/'H.npy',mmap_mode='r')
metrics=dict(s6d=list(err.shape),max_error_gap=gap,nearest_time_xy_m=np.quantile(time_dist,[0,.5,.95,1]).tolist(),
    nearest_time_10cm=int((time_dist<.1).sum()),ordering=dt_check,
    local_identical=bool(np.array_equal(measured,cache[0])),
    local_m2_gap=float(abs(loc['q_h']-mom['q'][0]).max()),local_q1_changes=int(sum((loc['h_pass']!=obs['h_pass']).ravel())))
paths=[]
for glob in ['S5B_*/*.py','S5B_*/legacy/utils/*.py','S5B_*/config.json','S5A_*/prepare_s5a.py','S7C1_*/*.py',
        'S7C1_*/run01/paired_backend.py','S7C1_*/config.json','S7A_*/analyze_s7a.py','S7B2_*/train*.py',
        'S7B2_*/prepare*.py','S5D_*/prepare*.py','S6C_*/prepare*.py','S4_*/estimate_s4.py','S6C_*/evaluate_s6c.py','S3_*/geometry_s3.py']:
    for f in sorted(here.parent.glob(glob)):
        paths.append(dict(file=str(f.relative_to(here.parent)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
table('provenance',paths)
write('extras',metrics)
print(metrics)
