"""Verify the archived networks against all predictions and loss treatments."""
from experiment import *
import csv
d=Data(cfg,out)
data=np.load(out/'predictions.npz')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert read_json(out/'plan.json')['source_sha256']==sha(base/'packed_training.py')
np.testing.assert_array_equal(data['index'],d.test)
np.testing.assert_allclose(data['truth'],d.gt[d.test],rtol=0,atol=0)
quality=d.weights_np['Q1'][d.test,:,0]>0
np.testing.assert_array_equal(quality.sum(1),data['n_ap'])
gate=d.sets['formal'].w['Q1'][:,:,0].cpu().numpy().astype(bool)
bad=[]
stats=[]
for name in ['B1','P2','Geometry-only','D2','D2-Shuffle']:
    for seed in seeds:
        p=path(name,seed)
        idx=np.flatnonzero((data['method']==name)&(data['seed']==str(seed)))
        assert len(idx)==1
        model=load_model(d,p)
        y=inference(d,model,d.test)
        old=data['xy'][idx[0]]
        gap=float(np.max(abs(old-y)))
        assert gap<2.e-5,(name,seed,gap)
        s=read_json(p/'train_status.json')
        assert s['epochs_completed']==100 and not s['nonfinite']
        assert s['epoch1_triplets_sha256']==read_json(path('D2',seed)/'train_status.json')['epoch1_triplets_sha256']
        hist=list(csv.DictReader(open(p/'loss.csv')))
        terms=np.array([[float(r[k]) for k in ['total','triplet','bilateration','box','h','v']] for r in hist])
        assert terms.shape==(100,6) and np.isfinite(terms).all()
        coeff=np.array([0 if name=='Geometry-only' else 1,int(name=='P2'),int(name=='P2'),5*int(name in ['Geometry-only','D2','D2-Shuffle']),0])
        gap_loss=float(np.max(abs(terms[:,0]-terms[:,1:]@coeff)))
        assert gap_loss<1e-5
        proj=d.geometry.project(torch.tensor(y,device=d.device))[:,:,0].cpu().numpy()
        target=d.obs['q_h'][d.test]
        residual=np.abs(proj-target)[quality].mean()
        stats.append(dict(method=name,seed=seed,max_inference_gap_m=gap,max_loss_gap=gap_loss,model_sha256=sha(p/'model.pth'),
                          first_triplets=s['epoch1_triplets_sha256'],batch_count=int(s['steps'])*len(hist),dir_residual=float(residual)))
write_csv(out/'replay.csv',stats)
permutation=np.load(out/'shuffle_map.npz')
np.testing.assert_array_equal(permutation['quality'],gate)
np.testing.assert_array_equal(permutation['destination'],d.fit_full)
assert not np.intersect1d(permutation['source'],d.test).size
assert np.isin(permutation['source'],d.fit_full).all()
print('CHECKED',len(stats),max(i['max_inference_gap_m'] for i in stats),max(i['max_loss_gap'] for i in stats))
