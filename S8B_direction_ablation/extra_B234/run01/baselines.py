"""Supplement B2/B3/B4 under the archived S8-B protocol. Run with python -B."""
from pathlib import Path
import numpy as np
import torch, os, sys, hashlib
here=Path(__file__).resolve().parent
out=here/'run01'
out.mkdir(exist_ok=True)
prior=here.parent/'run01'
base=next(here.parent.parent.glob('S5B_*'))
os.chdir(base)
sys.path.insert(0,str(base))
from train_s5b import Data,Treatment,read_json,write_csv,write_json,affine_b2,inference,load_model
from packed_training import PackedFit
cfg=read_json(base/'config.json')
seeds=cfg['formal_seeds']
assert seeds==list(range(10,20))
assert cfg==read_json(prior/'plan.json')['config']
def baseline(seed):
    return base/'run01/formal'/Treatment().key()/f'seed{seed}'
def path(m,s):
    return out/m/f'seed{s}'
def run():
    d=Data(cfg,out)
    source=(base/'packed_training.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest()==read_json(prior/'plan.json')['source_sha256']
    orig=np.load(prior/'split_indices.npz')
    for k in ('train','validation','original_train','test','raw_index','file_number','timestamp_s'):
        np.testing.assert_array_equal(orig[k],np.load(out/'split_indices.npz')[k])
    fit=PackedFit(d,'formal',seeds)
    train=d.fit_full
    n=len(train)
    assert n==13345 and len(d.test)==3336 and not np.intersect1d(train,d.test).size
    refs=np.array([np.random.RandomState(seed).choice(n,30,replace=False) for seed in seeds])
    mask=np.zeros((len(seeds),n),bool)
    mask[np.arange(len(seeds))[:,None],refs]=True
    assert (mask.sum(1)==30).all()
    assert not np.intersect1d(train[refs],d.test).size
    ref2=[]
    for seed in seeds:
        p=baseline(seed)
        z=np.load(p/'prediction.npz')
        np.testing.assert_array_equal(d.test,z['index'])
        b2=z['b2_reference_indices']
        assert len(np.unique(b2))==len(b2)==10 and np.isin(b2,train).all()
        t=read_json(p/'train_status.json')
        assert fit.cache[seed].hash==t['epoch1_triplets_sha256']
        model=load_model(d,p)
        pred=inference(d,model,d.test)
        np.testing.assert_array_equal(pred,z['xy'])
        xy,aff=affine_b2(pred,inference(d,model,b2),d.gt[b2])
        np.testing.assert_allclose(xy,z['b2_xy'],atol=1e-6,rtol=0)
        path('B2',seed).mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path('B2',seed)/'prediction.npz',xy=z['b2_xy'],index=d.test,refs=b2,affine=aff)
        ref2.append(b2)
    np.savez_compressed(out/'label_indices.npz',B2=ref2,B3=train[refs],B4=train,seeds=seeds)
    print('B2 archives verified',flush=True)
    # B3 uses the original triplets. B4 visits every training row once per epoch.
    a=source.index('            a,p,n=ti.unbind')
    b=source.index('        def update():',a)
    src=source[:a]+"""            hit=known[outer,xi]&valid_sample
            dist=torch.linalg.vector_norm(x-positions[outer,xi],dim=-1).square()
            supervised=(dist*hit).sum(1)/hit.sum(1).clamp(min=1)
            zero=torch.zeros_like(supervised)
            triplet=zero
            if arm=='B3':
                a,p,n=ti.unbind(dim=-1)
                residual=triplet_margin_loss(x[outer,a].reshape(-1,2),x[outer,p].reshape(-1,2),
                      x[outer,n].reshape(-1,2),margin=cfg['triplet_margin'],reduction='none').reshape(-1,size)
                triplet=(residual*valid_triplet).sum(dim=-1)/count[:,1]
            return torch.stack((triplet+supervised,triplet,supervised,hit.sum(1),zero,zero))

"""+source[b:]
    src=src.replace('        def forward():',"""        known=torch.as_tensor(label_mask,device=device)
        positions=torch.as_tensor(allowed_xy,device=device)
        def forward():""")
    src=src.replace('            write_json(path/\'train_status.json\',info)',"""            info.update(method=arm,coordinate_labels=int(label_mask[i].sum()))
            write_json(path/'train_status.json',info)""")
    src=src.replace('            write_csv(path/\'loss.csv\',losses[i])',"""            write_csv(path/'loss.csv',losses[i])""")
    (out/'backend.py').write_text(src)
    backend={}
    exec(compile(src,'supplement_baselines','exec'),backend)
    backend['LOG_TERMS']=('total','triplet','coordinate','reference_count','unused1','unused2')
    sampler=[]
    for method in ['B3','B4']:
        flags=mask if method=='B3' else np.ones_like(mask)
        allowed=np.zeros((*flags.shape,2),np.float32)
        for j,seed in enumerate(seeds):
            use=flags[j]
            allowed[j,use]=d.gt[train[use]]
            r=fit.cache[seed]
            if method=='B4':
                torch.manual_seed(seed)
                from packed_training import FCNet
                net=FCNet(416,(416,208,104,52,26),2)
                assert all(torch.equal(r.initial[k],a) for k,a in net.named_parameters())
                loader=torch.utils.data.DataLoader(torch.arange(n),batch_size=cfg['batch_size'],shuffle=True)
                for epoch in range(cfg['epochs']):
                    batches=list(loader)
                    assert torch.equal(torch.sort(torch.cat(batches)).values,torch.arange(n))
                    for step,ids in enumerate(batches):
                        i=epoch*r.steps+step
                        r.index[i].fill(0)
                        r.index[i,:len(ids)]=ids.numpy()
                        r.counts[i]=len(ids),0
                r.hash=''
            valid=np.arange(r.index.shape[-1])[None,:]<r.counts[:,:1]
            passed=valid&use[r.index]
            ids_seen=r.index[passed]
            assert np.array_equal(np.unique(ids_seen),np.flatnonzero(use))
            sampler.append(dict(method=method,seed=seed,coordinate_labels=int(use.sum()),batches=len(r.index),
                batches_with_labels=int(passed.any(1).sum()),label_exposures=int(passed.sum()),first_triplets=r.hash))
        backend.update(arm=method,label_mask=flags,allowed_xy=allowed)
        folders={seed:path(method,seed) for seed in seeds}
        statuses=backend['PackedFit'].train(fit,Treatment(),folders)
        for seed,p in folders.items():
            info=statuses[seed]
            assert info['method']==method and info['epochs_completed']==100 and not info['nonfinite']
            xy=inference(d,load_model(d,p),d.test)
            assert xy.shape==(3336,2) and np.isfinite(xy).all()
            np.savez_compressed(p/'prediction.npz',xy=xy,index=d.test)
        print(method,'saved',flush=True)
    write_csv(out/'sampling.csv',sampler)
    write_json(out/'locked.json',dict(epochs=100,settings=cfg,seeds=seeds,supervised_weight=1,
             label_counts=dict(B2=10,B3=30,B4=n),references='B2 archive; B3 RandomState(seed).choice without replacement',
             backend_source=hashlib.sha256(source.encode()).hexdigest()))
if __name__=='__main__':run()
