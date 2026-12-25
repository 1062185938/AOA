"""Export training reference identities, without copying position values."""
from baselines import *
ids=np.load(out/'label_indices.npz')
split=np.load(out/'split_indices.npz')
refs=[]
for k in ['B2','B3','B4']:
    for j,seed in enumerate(seeds if k!='B4' else ['all']):
        sel=ids[k][j] if k!='B4' else ids[k]
        assert len(np.intersect1d(sel,split['test']))==0
        for i in sel:
            refs.append(dict(method=k,seed=seed,index=int(i),file=int(split['file_number'][i]),raw=int(split['raw_index'][i]),time=float(split['timestamp_s'][i])))
write_csv(out/'reference_records.csv',refs)
assert len(refs)==13745
print('Training reference rows',len(refs))
