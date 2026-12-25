from baselines import *
import csv
d=Data(cfg,out)
ref=np.load(out/'label_indices.npz')
a=np.load(out/'predictions.npz')
old=np.load(prior/'predictions.npz')
assert np.array_equal(d.test,a['index']) and np.array_equal(a['index'],old['index'])
assert len(set(d.test))==3336 and np.isfinite(a['xy']).all()
assert all(not np.intersect1d(ref[m],d.test).size for m in ('B2','B3','B4'))
np.testing.assert_array_equal(ref['B4'],d.fit_full)
checks=[]
for name in ['B2','B3','B4']:
    for j,seed in enumerate(seeds):
        folder=path(name,seed)
        ids=ref[name] if name=='B4' else ref[name][j]
        expected={'B2':10,'B3':30,'B4':13345}[name]
        assert len(set(ids))==len(ids)==expected and np.isin(ids,d.fit_full).all()
        if name=='B2':
            net=load_model(d,baseline(seed))
            y=inference(d,net,d.test)
            b1=old['xy'][(old['method']=='B1')&(old['seed']==str(seed))][0]
            np.testing.assert_array_equal(b1,y)
            pred,transform=affine_b2(y,inference(d,net,ids),d.gt[ids])
            assert transform.shape[0]==3
        else:
            state=read_json(folder/'train_status.json')
            assert state['method']==name and not state['nonfinite'] and state['epochs_completed']==100
            pred=inference(d,load_model(d,folder),d.test)
            curve=list(csv.DictReader(open(folder/'loss.csv')))
            assert sum(int(r['steps']) for r in curve)==13400
            if name=='B3':
                assert state['epoch1_triplets_sha256']==read_json(baseline(seed)/'train_status.json')['epoch1_triplets_sha256']
            else:
                assert all(float(v['triplet'])==0 and abs(float(v['reference_count'])*134-13345)<.02 for v in curve)
        k=np.flatnonzero((a['method']==name)&(a['seed']==str(seed)))
        assert len(k)==1
        maxdiff=float(np.abs(pred-a['xy'][k[0]]).max())
        assert maxdiff<1e-5
        err=np.linalg.norm(pred-d.gt[d.test],axis=1)
        np.testing.assert_allclose(err,a['error'][k[0]],atol=1e-5,rtol=0)
        model=baseline(seed) if name=='B2' else folder
        checks.append(dict(method=name,seed=seed,references=expected,test_intersection=0,unique_test=len(set(d.test)),max_abs_delta=maxdiff,
                           MDE=float(err.mean()),P95=float(np.percentile(err,95)),model_hash=hashlib.sha256((model/'model.pth').read_bytes()).hexdigest()))
for m in set(old['method']):
    for key in ['xy','error','seed']:
        np.testing.assert_array_equal(a[key][a['method']==m],old[key][old['method']==m])
write_csv(out/'replay.csv',checks)
print('Verified',len(checks),'additional runs; identical original six methods. Max prediction delta',max(r['max_abs_delta'] for r in checks))
