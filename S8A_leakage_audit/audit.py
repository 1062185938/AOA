"""S8-A. Run from this directory with python -B. No optimization steps."""
from pathlib import Path
import numpy as np
import os, sys, json, csv, hashlib
from unittest.mock import patch
import torch
from types import SimpleNamespace
here=Path(__file__).resolve().parent
out=here/'run01'
out.mkdir(exist_ok=True)
base=next(here.parent.glob('S5B_*'))
c=next(here.parent.glob('S7C1_*'))
cr=c/'run01'
sys.path.insert(0,str(c))
import train as multi
import train_s5b as s
from packed_training import build_seed
os.chdir(base)
cfg=s.read_json(base/'config.json')
d2=base/'run01/formal/B1-cos-Q1-h5-v0'
v=s.read_npz(cr/'inputs/paired.npz')
def write(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
def table(name,items):
    with open(out/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def permute(*parts):
    perm=np.arange(16681)
    rng=np.random.default_rng(8301)
    for ids in parts:
        order=rng.permutation(ids)
        perm[order]=np.roll(order,1)
    return perm
def data(mode):
    p=permute(v['train'],v['validation']) if mode!='original' else np.arange(16681)
    original=np.load
    read=s.read_npz
    def load(path,*args,**kw):
        a=original(path,*args,**kw)
        if Path(path).name=='UE_pos.npy':return a[p]
        return a
    def ref(path):
        a=read(path)
        if Path(path).name=='truth_eval.npz' and mode=='shuffle':
            a['ue_xyz_m']=a['ue_xyz_m'][p]
        return a
    with patch.object(s,'read_npz',ref),patch.object(np,'load',load):
        d=s.Data(cfg,out/mode)
    return d
def replay(d,stage,seed):
    fit=d.sets[stage]
    r=build_seed(d,fit,seed,100)
    stats=np.zeros(7,np.int64)
    h=hashlib.sha256()
    flags=np.zeros(len(d.gt),int)
    flags[fit.index]=1
    for start in range(0,len(r.index),1000):
        sl=slice(start,start+1000)
        tri=np.take_along_axis(r.index[sl],r.mapped[sl].reshape(len(r.index[sl]),-1),axis=1).reshape(-1,100,3)
        ii=fit.index[tri[np.arange(100)<r.counts[sl,1,None]]]
        h.update(ii.tobytes())
        a,p,n=ii.T
        ts=d.timestamp.astype(np.float32)
        stats+=[len(a),*(flags[ii]==0).sum(0),np.sum(a==n),np.sum(n==p),np.sum(abs(ts[a]-ts[n])<=5)]
    return dict(stage=stage,seed=seed,total=int(stats[0]),anchor_out=int(stats[1]),pos_out=int(stats[2]),
                neg_out=int(stats[3]),anchor_eq_negative=int(stats[4]),positive_eq_negative=int(stats[5]),
                within_5s_negative=int(stats[6]),first=r.hash,all_epochs=h.hexdigest())
def sampler():
    d=data('original')
    b=data('shuffle')
    checks=[]
    charts=rows(cr/'formal_final.csv')
    for stage in ['formal','scan']:
        for seed in range(10,20 if stage=='formal' else 13):
            rec=replay(d,stage,seed)
            if seed==10:
                assert rec==replay(b,stage,seed)
            ref=[i['first_triplets'] for i in charts if int(i['seed'])==seed] if stage=='formal' else []
            if stage=='formal':
                ref.append(s.read_json(d2/f'seed{seed}/train_status.json')['epoch1_triplets_sha256'])
            else:
                ref.extend(i['first_triplets'] for i in rows(cr/'scan_results.csv') if int(i['seed'])==seed and 'first_triplets' in i)
            rec.update(refs=len(ref),matches=ref.count(rec['first']),shuffle_checked=seed==10)
            checks.append(rec)
            print(rec,flush=True)
            table('sampler',checks)
if __name__=='__main__' and 'sampler' in sys.argv:sampler()
