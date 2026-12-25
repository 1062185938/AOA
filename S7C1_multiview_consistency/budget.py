"""Time the unmodified C0 with the same GPU seed packing as C1/C2/C3."""
from train import *
from dataclasses import replace


def main():
    base=read_json(BASE/'config.json')
    for k in ('legacy_dir','s5a_dir','data_dir'):
        base[k]=str((BASE/base[k]).resolve())
    folder=root/'budget_audit'
    folder.mkdir(exist_ok=True)
    d=Data(base,folder)
    split=read_npz(root/'split_indices.npz')
    v=read_npz(root/'inputs/paired.npz')
    treatment=Treatment(**read_json(BASE/'run01/selected_plan.json')['methods']['D2'])
    h=np.load(root/'inputs/H.npy',mmap_mode='r')
    d.x_cpu=FeatureExtractor('abs').feature_extract(torch.from_numpy(h[0].copy()),4)
    d.x=d.x_cpu.to(d.device)
    d.targets['cos'][:,:,0]=torch.from_numpy(v['q'][0]).to(d.device)
    mask=np.zeros((len(d.x),4,2),dtype=np.float32)
    mask[:,:,0]=v['w'][0]
    d.weights['Uniform']=torch.from_numpy(mask).to(d.device)
    d.sets['formal']=d.prepare(d.fit_full)
    fit=PackedFit(d,'formal',seeds)
    paths={s:folder/f'seed{s}' for s in seeds}
    fit.train(replace(treatment,quality='Uniform'),paths)
    result=[]
    for r in csv_rows(root/'formal_results.csv'):
        if r['method']!='C0':
            continue
        z=int(r['seed'])
        status=read_json(paths[z]/'train_status.json')
        assert status['epoch1_triplets_sha256']==r['first_triplets']
        xy=inference(d,load_model(d,paths[z]),d.test)
        pred=read_npz(r['chart'])
        np.testing.assert_array_equal(pred['index'],d.test)
        delta=np.linalg.norm(xy-pred['xy'][0],axis=1)
        result.append(dict(seed=z,seconds=status['seconds'],mean_replay_shift_m=float(delta.mean()),
                           max_replay_shift_m=float(delta.max()),epochs=status['epochs_completed']))
    csv_write(root/'c0_timing.csv',result)
    print(result)


if __name__=='__main__':
    main()
