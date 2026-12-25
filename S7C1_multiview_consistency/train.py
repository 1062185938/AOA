"""Re-use S7-B2 initialization, D2, trajectory sampler and packed CUDA updates."""
from pathlib import Path
import sys,time,hashlib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
B2=HERE.parent/'S7B2_snr_blind_direction_screening'
sys.path.insert(0,str(B2))
from train_s7b2 import (BASE,S7B1,Data,FeatureExtractor,Treatment,load_model,inference,
                        read_json,write_json,read_npz,csv_rows,csv_write,save_predictions)
from packed_training import PackedFit

cfg=read_json(HERE/'config.json')
seeds=cfg['seeds']
root=HERE/cfg['output']
labels=['measured','snr20','snr15','snr10','snr5','snr0','independent_ap']
legacy=B2/'run01/homogeneous'


def make_trainer():
    src=(BASE/'packed_training.py').read_text()
    def edit(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    edit('        def forward():','''        paired=self.family in ("C2","C3")
        mixed=self.family in ("C1","C3")
        decision=self.schedule
        view_x,view_q,view_w=self.views
        ramp=self.ramp

        def network(x):
            for layer,(weight,bias) in enumerate(zip(values[::2],values[1::2])):
                x=torch.baddbmm(bias[:,None,:],x,weight.transpose(-2,-1))
                if layer < len(values)//2-1:
                    x=torch.relu(x)
            return x

        def forward():''')
    start=src.index('            x=fit.x[xi]')
    stop=src.index('            a,p,n=ti.unbind',start)
    src=src[:start]+'''            epoch_id=torch.div(record,steps,rounding_mode='floor')
            choice=decision.index_select(0,epoch_id).squeeze(0)[outer,xi].long()
            noisy=choice%11
            clean_flag=choice>=11
            view=torch.where(clean_flag,0,noisy) if mixed else torch.zeros_like(noisy)
            consistency=fit.x.new_zeros(len(runs))
            if paired:
                clean,student=network(torch.cat([view_x[0,xi],view_x[noisy,xi]],dim=1)).split(width,dim=1)
                x=torch.where(clean_flag[:,:,None],clean,student) if mixed else clean
                consistency=((student-clean.detach()).square().sum(-1)*valid_sample).sum(-1)/count[:,0]
            else:
                x=network(view_x[view,xi])
'''+src[stop:]
    edit('observation_weights=w[xi]*','observation_weights=view_w[view,xi]*')
    edit('item=(pred-target[xi]).square()','item=(pred-view_q[view,xi]).square()')
    edit('            return torch.stack((total,triplet,bilateral,box,horizontal,vertical))',
         '''            lam=ramp.index_select(0,record).squeeze(0)*self.strength
            return torch.stack((total+lam*consistency,triplet,consistency,lam*consistency,horizontal,vertical))''')
    edit('from train_s5b import LOG_TERMS,','from train_s5b import')
    edit('from dataclasses import asdict',"LOG_TERMS=('total','triplet','consistency','weighted_consistency','h','v')\nfrom dataclasses import asdict")
    path=root/'paired_backend.py'
    path.write_text(src)
    ns={}
    exec(compile(src,str(path),'exec'),ns)
    return ns['PackedFit']


def schedule(runner,ids):
    # Generate the same augmented view per source and epoch in every arm.
    n=len(ids)
    items=[]
    for seed in seeds:
        cache=runner.cache[seed]
        rng=np.random.default_rng([cfg['augmentation_seed'],seed])
        offsets=rng.integers(0,6,n)
        codes=np.empty((cfg['epochs'],n),np.int16)
        for epoch in range(cfg['epochs']):
            slot=(offsets+epoch)%6
            noisy=np.where(slot==0,rng.integers(1,6,n),slot)
            codes[epoch]=noisy+5*rng.integers(0,2,n)+11*(slot==0)
        items.append(codes)
    return np.stack(items,axis=1).astype(np.int16)


def views(d,ids,h,v):
    train_ids=d.fit_scan if len(ids)==10676 else d.fit_full
    np.testing.assert_array_equal(train_ids,ids)
    assert not np.intersect1d(ids,d.test).size
    x=torch.stack([FeatureExtractor('abs').feature_extract(torch.from_numpy(np.asarray(h[i,ids])),4)
                   for i in range(11)]).to(d.device)
    np.testing.assert_array_equal(x[0].cpu().numpy(),d.x_cpu[ids].numpy())
    q=torch.zeros((11,len(ids),4,2),device=d.device)
    w=torch.zeros_like(q)
    q[:,:,:,0]=torch.as_tensor(v['q'][:,ids],device=d.device)
    w[:,:,:,0]=torch.as_tensor(v['w'][:,ids],device=d.device)
    assert torch.isfinite(q).all() and torch.isfinite(x).all()
    return x,q,w


def probe(d,p,ids,features):
    model=load_model(d,p)
    return np.stack([inference(d,model,np.arange(len(ids))) for d.x_cpu in features])


def batch(stage,d,run,method,strength,ids,features,hist):
    label=f'{method}_{strength}' if strength else method
    run.family=method
    run.strength=strength
    if method=='C0':
        paths={s:Path(hist[s]['prediction']).parent for s in seeds}
    else:
        paths={s:root/stage/label/f'seed{s}' for s in seeds}
        run.train(d.template,paths)
    items=[]
    for seed,p in paths.items():
        status=read_json(p/'train_status.json')
        cache=run.cache[seed]
        assert status['epochs_completed']==100 and not status['nonfinite']
        assert status['steps']==cache.steps and status['epoch1_triplets_sha256']==cache.hash
        assert status['lambda_h']==5 and status['direction']=='cos'
        file=root/'charts'/stage/label/f'seed{seed}.npz'
        file.parent.mkdir(parents=True,exist_ok=True)
        if not file.exists():
            xy=probe(d,p,ids,features)
            assert xy.shape==(7,len(ids),2) and np.isfinite(xy).all()
            if method=='C0':
                prev=read_npz(p/'prediction.npz')
                np.testing.assert_array_equal(prev['index'],ids)
                np.testing.assert_allclose(prev['xy'],xy[0],rtol=0,atol=2e-5)
            np.savez_compressed(file,index=ids,xy=xy,views=labels)
        saved=read_npz(file)
        np.testing.assert_array_equal(saved['index'],ids)
        xy=saved['xy']
        losses=csv_rows(p/'loss.csv')
        assert len(losses)==100 and np.isfinite([float(r['total']) for r in losses]).all()
        if strength:
            assert all(float(r['weighted_consistency'])==0 for r in losses[:cfg['warmup_epochs']])
            assert float(losses[-1]['weighted_consistency'])>0
        rec=dict(method=method,weight=strength,seed=seed,stage=stage,chart=str(file),train_dir=str(p),
                 steps=cache.steps,epochs=cache.epochs,first_triplets=cache.hash,seconds=float(status['seconds']),
                 source='S7B2' if method=='C0' else 'S7C1')
        if stage=='scan':
            # Evaluation-only UE labels. No gradients and no fitted calibration.
            error=np.linalg.norm(xy-d.gt[ids],axis=-1)
            for j,level in enumerate(labels):
                items.append(dict(**rec,level=level,MDE=float(error[j].mean()),P95=float(np.percentile(error[j],95)),
                                  bias=float(np.linalg.norm(xy[j]-xy[0],axis=1).mean())))
        else:
            items.append(rec)
    return items


def main():
    start=time.monotonic()
    base=read_json(BASE/'config.json')
    for k in ('legacy_dir','s5a_dir','data_dir'):
        base[k]=str((BASE/base[k]).resolve())
    d=Data(base,root)
    d.template=Treatment(**read_json(BASE/'run01/selected_plan.json')['methods']['D2'])
    assert (d.template.base,d.template.direction,d.template.lambda_h,d.template.lambda_v)==('B1','cos',5,0)
    v=read_npz(root/'inputs/paired.npz')
    split=read_npz(root/'split_indices.npz')
    for key in split:
        if key in v:
            np.testing.assert_array_equal(split[key],v[key])
    h=np.load(root/'inputs/H.npy',mmap_mode='r')
    d.x_cpu=FeatureExtractor('abs').feature_extract(torch.from_numpy(h[0].copy()),4)
    d.x=d.x_cpu.to(d.device)
    d.targets['cos'][:,:,0]=torch.from_numpy(v['q'][0]).to(d.device)
    mask=np.zeros((len(d.x),4,2),dtype=np.float32)
    mask[:,:,0]=v['w'][0]
    d.weights['Uniform']=torch.from_numpy(mask).to(d.device)
    cls=make_trainer()
    for stage,fit,ids,table in [('scan',d.fit_scan,d.val,'pilot_validation'),('formal',d.fit_full,d.test,'per_seed_metrics')]:
        file=root/'selection.json'
        if stage=='scan' and file.exists():
            continue
        if stage=='formal':
            selection=read_json(file)
            assert not selection['test_used']
        d.x_cpu=FeatureExtractor('abs').feature_extract(torch.from_numpy(h[0].copy()),4)
        d.sets[stage]=d.prepare(fit)
        runner=cls(d,stage,seeds)
        runner.views=views(d,fit,h,v)
        codes=schedule(runner,fit)
        runner.schedule=torch.as_tensor(codes,device=d.device)
        steps=runner.cache[seeds[0]].steps
        warm=cfg['warmup_epochs']
        scale=np.clip((np.arange(cfg['epochs'])+1-warm)/cfg['ramp_epochs'],0,1)
        runner.ramp=torch.as_tensor(np.repeat(scale,steps),device=d.device,dtype=torch.float32)
        counts=[]
        for i,s in enumerate(seeds):
            r=runner.cache[s]
            assert r.steps==steps and r.epochs==100 and (fit==runner.fit.index).all()
            chosen=codes[np.arange(len(r.index))[:,None]//steps,i,r.index]
            used=chosen[np.arange(r.index.shape[1])[None,:]<r.counts[:,:1]]
            exposure=np.bincount(np.where(used>=11,0,1+(used-1)%5),minlength=6)
            counts.append(dict(stage=stage,seed=s,records=len(fit),source_exposures=len(used),
                              triplets=int(r.counts[:,1].sum()),steps=steps*100,
                              schedule_sha256=hashlib.sha256(codes[:,i].tobytes()).hexdigest(),
                              **{name:int(val) for name,val in zip(labels,exposure)}))
        csv_write(root/f'{stage}_exposure.csv',counts)
        eval_views=[0,1,2,3,4,5,12 if stage=='scan' else 11]
        features=[FeatureExtractor('abs').feature_extract(torch.from_numpy(h[j,ids]),4) for j in eval_views]
        hist={int(r['seed']):r for r in csv_rows(legacy/f'{table}.csv') if r['state']=='measured' and r['method']=='Uniform'}
        for s in seeds:
            assert hashlib.sha256(v['w'][0,fit].tobytes()).hexdigest()==hist[s]['mask_sha256']
        grid=[('C0',0),('C1',0)]
        for m in ('C2','C3'):
            grid.extend((m,a) for a in (cfg['weights'] if stage=='scan' else [selection['weights'][m]]))
        rows=[]
        for m,a in grid:
            latest=batch(stage,d,runner,m,a,ids,features,hist)
            rows.extend(latest)
            csv_write(root/f'{stage}_results.csv',rows)
            print(stage,m,a,'complete',len(rows),round(time.monotonic()-start,2),flush=True)
        if stage=='scan':
            summary=[]
            for m,a in grid:
                subset=[r for r in rows if r['method']==m and r['weight']==a]
                assert len(subset)==21
                summary.append(dict(method=m,weight=a,**{k:float(np.mean([r[k] for r in subset])) for k in ['MDE','P95','bias']}))
            csv_write(root/'validation_grid.csv',summary)
            weights={m:min((r for r in summary if r['method']==m),key=lambda r:(r['MDE'],r['P95']))['weight'] for m in ('C2','C3')}
            write_json(file,dict(weights=weights,test_used=False,rule=cfg['selection'],validation_records=len(ids)))
            print('Locked',weights,flush=True)
        else:
            assert len(rows)==12
            write_json(root/'trained.json',dict(formal_predictions=len(rows)*7,metrics_coordinates='direct',test_used_for_selection=False,
                       elapsed_s=time.monotonic()-start,UE_training_labels=False,features='Local abs 416',baseline='measured Uniform'))


if __name__=='__main__':
    main()
