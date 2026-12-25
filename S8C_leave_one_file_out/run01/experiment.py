"""S8-C. Frozen S5-B settings, independent output. Run under the historical CUDA environment."""
from pathlib import Path
import sys,os,hashlib,time
import numpy as np
import torch
here=Path(__file__).resolve().parent
root=here/'run01'
out=root
out.mkdir(exist_ok=True)
base=next(here.parent.glob('S5B_*'))
os.chdir(base)
sys.path.insert(0,str(base))
from train_s5b import Data, Treatment, read_json,write_json,write_csv,load_model,inference
from packed_training import PackedFit
cfg=read_json(base/'config.json')
plan=read_json(base/'run01/selected_plan.json')
seeds=cfg['formal_seeds']
setting=Treatment(**plan['methods']['D2'])
assert (setting.direction,setting.quality,setting.lambda_h,setting.lambda_v)==('cos','Q1',5,0)
assert seeds==list(range(10,20)) and cfg['epochs']==100
seeds=[10,11,12]
old=next(here.parent.glob('S8B_*'))/'run01'
methods=['B1','P2','Geometry-only','D2','D2-Shuffle','Classical AoA']
def path(m,seed):return out/m/f'seed{seed}'
def permute(q,mask,seed):
    # Independent derangement for each AP among fit rows with reliable observations.
    idx=np.tile(np.arange(len(q))[:,None],(1,4))
    for j in range(4):
        ids=np.where(mask[:,j])[0]
        rng=np.random.default_rng([8201,seed,j])
        while True:
            source=rng.permutation(ids)
            if np.all(source!=ids):break
        idx[ids,j]=source
    assert np.all(np.sort(idx,axis=0)==np.arange(len(q))[:,None])
    assert np.all(mask==np.take_along_axis(mask,idx,0))
    return idx,np.take_along_axis(q,idx,0)
def run(data,f):
    global out
    out=root/f'cf{f:02d}'
    out.mkdir(exist_ok=True)
    files=data.obs['file_number']
    data.test=np.flatnonzero(files==f)
    data.fit_full=np.flatnonzero(files!=f)
    assert len(data.test)+len(data.fit_full)==16681 and not np.intersect1d(data.test,data.fit_full).size
    ts=data.timestamp
    from scipy.spatial import cKDTree
    gaps=cKDTree(ts[data.fit_full,None]).query(ts[data.test,None])[0]
    assert gaps.min()>cfg['tc_s']
    data.sets['formal']=data.prepare(data.fit_full)
    np.savez_compressed(out/'split_indices.npz',train=data.fit_full,test=data.test,**{k:data.obs[k] for k in ['stride5_index','file_number','raw_index','timestamp_s']})
    src0=(base/'packed_training.py').read_text()
    check=next(line for line in src0.splitlines() if 'np.testing.assert_array_equal(np.random.choice(' in line)
    code=src0.replace(check,"    assert np.array_equal(fit.index, data.fit_full) and not np.intersect1d(fit.index,data.test).size")
    ns={}
    exec(compile(code,'fold_sampler','exec'),ns)
    fit=ns['PackedFit'](data,'formal',seeds)
    data_ref=fit.fit
    cos=data_ref.q['cos']
    q=cos[:,:,0].cpu().numpy()
    mask=data_ref.w['Q1'][:,:,0].cpu().numpy()>0
    swapped=[]
    maps=[]
    for seed in seeds:
        sample=fit.cache[seed]
        # Verify all used indices; the same sampler cache is reused in the five neural arms.
        assert np.all((sample.index>=0)&(sample.index<len(data.fit_full)))
        assert np.all((sample.mapped>=0)&(sample.mapped<sample.counts[:,0,None,None]))
        ii,qq=permute(q,mask,seed)
        maps.append(data_ref.index[ii])
        swapped.append(qq)
    np.savez_compressed(out/'shuffle_map.npz',source=np.asarray(maps),destination=data_ref.index,quality=mask,seeds=seeds)
    shuffled=torch.tensor(np.array(swapped),device=data.device)
    assert not np.intersect1d(np.asarray(maps),data.test).size
    src=code
    # Pass a seed-specific table while preserving original sampler, initialization, and ordering.
    src=src.replace('        def forward():',"""        order=torch.tensor([all_seeds.index(i) for i in seeds],device=device)
        replacement=permutations.index_select(0,order) if ablation=='D2-Shuffle' else None
        def forward():""")
    src=src.replace('                    item=(pred-target[xi]).square()',"""                    obs=target[xi]
                    if replacement is not None:
                        obs=obs.clone()
                        obs[:,:,:,0]=replacement[outer,xi]
                    item=(pred-obs).square()""")
    src=src.replace('            total=triplet+',"""            if ablation=='Geometry-only':
                triplet=zero
            total=triplet+""")
    assert 'replacement[outer,xi]' in src and 'triplet=zero' in src
    (out/'backend.py').write_text(src)
    write_json(out/'plan.json',dict(config=cfg,d2=plan['methods']['D2'],methods=['B1','P2','Geometry-only','D2','D2-Shuffle','Classical AoA'],
         shuffle='seed sequence [8201,seed,AP], derangement inside the Q1-passing formal training pool per AP, once per seed',
         geometry_only='same unique source batches; zero triplet term',classical='same M2 and Q1; multi-AP bounded direction-cosine least squares',
         legacy=str(base),sampler='historical including interval boundary',source_sha256=hashlib.sha256((base/'packed_training.py').read_bytes()).hexdigest()))
    back=dict(all_seeds=seeds,permutations=shuffled)
    exec(compile(src,'s8b_backend','exec'),back)
    for m in methods[:-1]:
        back['ablation']=m
        paths={seed:path(m,seed) for seed in seeds}
        status=back['PackedFit'].train(fit,Treatment(**plan['methods'][m]) if m in ('B1','P2') else setting,paths)
        for seed,p in paths.items():
            assert status[seed]['epoch1_triplets_sha256']==fit.cache[seed].hash and not status[seed]['nonfinite']
            y=inference(data,load_model(data,p),data.test)
            assert y.shape==(len(data.test),2) and np.isfinite(y).all()
            np.savez_compressed(p/'prediction.npz',index=data.test,xy=y)
        print(m,'predictions ready',flush=True)
    write_json(out/'trained.json',dict(test_file=f,train=len(data.fit_full),test=len(data.test),gap_s=float(gaps.min()),epochs=100,seeds=seeds))
if __name__=='__main__':
    assert read_json(old/'plan.json')['source_sha256']==hashlib.sha256((base/'packed_training.py').read_bytes()).hexdigest()
    d=Data(cfg,root/'legacy_check')
    for f in (2,3,4):
        print('Hold out cf0',f,flush=True)
        run(d,f)
    write_json(root/'done.json',dict(fits=45))

