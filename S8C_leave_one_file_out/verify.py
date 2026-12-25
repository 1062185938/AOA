"""Replay each checkpoint on its entire held-out file. No optimizer calls."""
from experiment import *
from scipy.spatial import cKDTree
import csv
d=Data(cfg,root/'legacy_check')
records=[]
spatial=[]
check=np.zeros(16681,int)
for f in [2,3,4]:
    fold=root/f'cf{f:02d}'
    v=np.load(fold/'scored.npz')
    split=np.load(fold/'split_indices.npz')
    ix=v['index']; train=split['train']
    check[ix]+=1
    assert set(d.obs['file_number'][train])=={2,3,4}-{f} and set(d.obs['file_number'][ix])=={f}
    assert not np.intersect1d(ix,train).size and len(train)+len(ix)==16681
    assert np.isin(np.load(fold/'shuffle_map.npz')['source'],train).all()
    for label in methods[:-1]:
        for seed in seeds:
            p=fold/label/f'seed{seed}'
            output=inference(d,load_model(d,p),ix)
            previously=v['xy'][(v['method']==label)&(v['seed']==str(seed))][0]
            maximum=float(np.abs(output-previously).max())
            assert maximum<=1e-5
            status=read_json(p/'train_status.json')
            assert status['steps']==int(np.ceil(len(train)/100))
            assert len(list(csv.DictReader(open(p/'loss.csv'))))==100
            records.append(dict(file=f,method=label,seed=seed,test=len(ix),steps=status['steps'],max_difference=maximum,
                                sampler=status['epoch1_triplets_sha256'],weight_hash=hashlib.sha256((p/'model.pth').read_bytes()).hexdigest()))
    # What is the coverage by trajectories in the original and held-out training pools?
    pool=np.setdiff1d(np.arange(16681),np.load(old/'predictions.npz')['index'])
    for key,fit,ii in [('old',pool,ix[v['paired']]),('new',train,ix[v['paired']]),('full',train,ix)]:
        gap=cKDTree(d.timestamp[fit,None]).query(d.timestamp[ii,None])[0]
        meters=cKDTree(d.gt[fit]).query(d.gt[ii])[0]
        spatial.extend([dict(file=f,protocol=key,record=int(i),nearest_time_s=float(a),nearest_space_m=float(b)) for i,a,b in zip(ii,gap,meters)])
    assert all(len({rec['sampler'] for rec in records if rec['file']==f and rec['seed']==seed})==1 for seed in seeds)
assert np.all(check==1) and len(records)==45
write_csv(root/'verification.csv',records)
write_csv(root/'overlap.csv',spatial)
print('Verified',len(records),max(z['max_difference'] for z in records),len(check))
