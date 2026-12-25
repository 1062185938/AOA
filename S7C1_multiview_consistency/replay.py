"""Give C0 the same three-seed training backend and timing conditions as the other arms."""
from train import *


def main():
    original=csv_rows(root/'formal_results.csv')
    assert len(original)==12 and (root/'c0_timing.csv').exists()
    base=read_json(BASE/'config.json')
    for key in ('legacy_dir','s5a_dir','data_dir'):
        base[key]=str((BASE/base[key]).resolve())
    d=Data(base,root/'budget_audit')
    h=np.load(root/'inputs/H.npy',mmap_mode='r')
    feats=[FeatureExtractor('abs').feature_extract(torch.from_numpy(h[j,d.test]),4) for j in [0,1,2,3,4,5,11]]
    comparison=[]
    for r in original:
        if r['method']!='C0':
            continue
        p=root/'budget_audit'/f"seed{r['seed']}"
        status=read_json(p/'train_status.json')
        assert status['epoch1_triplets_sha256']==r['first_triplets']
        assert status['epochs_completed']==100 and status['steps']==134
        xy=probe(d,p,d.test,feats)
        prior=read_npz(r['chart'])
        np.testing.assert_array_equal(prior['index'],d.test)
        for j,l in enumerate(labels):
            for method,x in [('C0_history',prior['xy'][j]),('C0_replay',xy[j])]:
                err=np.linalg.norm(x-d.gt[d.test],axis=1)
                comparison.append(dict(source=method,seed=r['seed'],level=l,MDE=float(err.mean()),
                                       P95=float(np.percentile(err,95)),mean_shift=float(np.linalg.norm(x-(prior['xy'][0] if method=='C0_history' else xy[0]),axis=1).mean())))
        path=root/'charts/formal/C0_replay'/f"seed{r['seed']}.npz"
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,index=d.test,xy=xy,views=labels)
        r.update(chart=str(path),train_dir=str(p),source='S7C1-budget',seconds=status['seconds'])
    csv_write(root/'c0_replay_comparison.csv',comparison)
    csv_write(root/'formal_final.csv',original)
    print('C0 budget replay ready',flush=True)


if __name__=='__main__':
    main()
