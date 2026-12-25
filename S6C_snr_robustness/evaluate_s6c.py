"""Stream independent CPU metrics from the frozen chart predictions."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors

BASE=Path('../S5B_joint_training').resolve()
sys.path.insert(0,str(BASE/'legacy'))
from utils.cc_helpers import compute_KS_from_D, compute_RD_from_D, evaluate_cc


METRICS=('MDE','P95','RMSE','TW','CT','KS','RD')
TRUTH=None
IDS=None
REF_D=None
REF_RANK=None
REF_NEIGHBORS=None
K=None


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,body):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(body,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def ranks(distance):
    n=len(distance)
    np.fill_diagonal(distance,np.inf)
    indices=np.argsort(distance,axis=1)
    np.fill_diagonal(distance,0)
    pos=np.empty((n,n),dtype=np.int16)
    pos[np.arange(n)[:,None],indices]=np.arange(1,n+1,dtype=np.int16)
    return pos


def neighbors(x,k):
    return NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False)


def init(ids,truth):
    global IDS,TRUTH,REF_D,REF_RANK,REF_NEIGHBORS,K
    IDS,TRUTH=ids,truth
    K=int(.05*len(truth))
    REF_D=euclidean_distances(truth,truth)
    REF_RANK=ranks(REF_D)
    REF_NEIGHBORS=neighbors(truth,K)


def trust(rank,select):
    n=len(rank)
    misses=rank[np.arange(n)[:,None],select]-K
    return float(1-np.maximum(misses,0).sum()*(2./(n*K*(2*n-3*K-1))))


def score(xy,archived=None):
    assert xy.shape==TRUTH.shape and np.isfinite(xy).all()
    errors=np.linalg.norm(xy-TRUTH,axis=1).astype(np.float64)
    coords=xy.astype(np.float64)
    centered=coords-coords.mean(axis=0)
    cov=centered.T@(TRUTH.astype(np.float64)-TRUTH.mean(axis=0,dtype=np.float64))
    s=np.linalg.svd(cov,compute_uv=False)
    orientation='undefined' if s[0]<=0 or s[1]/s[0]<=1e-8 else ('reflected' if np.linalg.det(cov)<0 else 'same')
    spread=np.linalg.svd(centered,compute_uv=False)/np.sqrt(len(xy))
    stable=bool(spread[0]>1e-8)
    collapsed=bool(not stable or spread[1]/spread[0]<.01)
    values=dict(TW=None,CT=None,KS=None,RD=None)
    if stable and archived is not None and all(archived.get(k) is not None for k in values):
        values={k:archived[k] for k in values}
    elif stable:
        distance=euclidean_distances(xy,xy)
        values.update(TW=trust(REF_RANK,neighbors(xy,K)), CT=trust(ranks(distance),REF_NEIGHBORS),
                      KS=float(compute_KS_from_D(REF_D,distance)), RD=float(compute_RD_from_D(REF_D,distance)))
    return dict(MDE=float(errors.mean()),P95=float(np.percentile(errors,95)),
                RMSE=float(np.sqrt(np.square(errors).mean())),**values,orientation=orientation,
                collapsed=int(collapsed),long_sd_m=float(spread[0]))


def calculate(path):
    path=Path(path)
    with np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(d['index'],IDS)
        xy=d['xy']
    archive=path.with_name('test_base.json')
    return score(xy,read_json(archive) if archive.exists() else None)


def verify(root):
    d=Path('../S5D_ap_async/run01/local/formal')
    values=[]
    for name,seed in [('P2',10),('D2',10)]:
        path=d/name/f'seed{seed}'/'prediction.npz'
        with np.load(path,allow_pickle=False) as p:
            np.testing.assert_array_equal(IDS,p['index'])
            xy=p['xy']
        current=score(xy)
        archive=read_json(path.with_name('test_base.json'))
        legacy=dict(zip(('TW','CT'),evaluate_cc(TRUTH,xy,'TW-CT')))
        legacy.update(dict(zip(('KS','RD'),evaluate_cc(TRUTH,xy,'KS-RD'))))
        diffs={key:float(abs(current[key]-legacy[key])) for key in legacy}
        np.testing.assert_allclose([current[k] for k in legacy],[legacy[k] for k in legacy],rtol=0,atol=1e-10)
        np.testing.assert_allclose([current[k] for k in legacy],[archive[k] for k in legacy],rtol=0,atol=1e-10)
        values.append(dict(method=name,seed=seed,absolute_difference=diffs))
    write_json(root/'metric_parity.json',values)


def aggregate(root,rows):
    summary,pairs=[],[]
    groups={}
    for r in rows:
        group=(r['protocol'],r['train'],r['test'],r['method'])
        groups.setdefault(group,[]).append(r)
    seen={(r['protocol'],r['train'],r['test'],r['method'],r['seed']):r for r in rows}
    for (proto,train,test,method),v in groups.items():
        prefix=dict(protocol=proto,train=train,test=test,method=method)
        r=dict(**prefix,seeds=len(v))
        for metric in METRICS:
            a=np.array([t[metric] for t in v if t[metric] is not None])
            r[f'{metric}_mean']=float(a.mean()) if len(a) else None
            r[f'{metric}_sd']=float(a.std(ddof=1)) if len(a)>1 else None
            r[f'{metric}_n']=len(a)
        r.update(reflected=sum(t['orientation']=='reflected' for t in v),
                 orientation_undefined=sum(t['orientation']=='undefined' for t in v),
                 collapsed=sum(t['collapsed'] for t in v))
        summary.append(r)
        for t in v:
            seed=t['seed']
            if method in ('D2-U0','D2-U2'):
                for reference in ('B1','P2','D2-U0'):
                    if reference==method or (proto,train,test,reference,seed) not in seen:
                        continue
                    b=seen[proto,train,test,reference,seed]
                    pairs.append(dict(**prefix,reference=reference,seed=seed,
                                      delta_MDE=t['MDE']-b['MDE'],delta_P95=t['P95']-b['P95']))
    write_csv(root/'per_seed_metrics.csv',rows)
    write_csv(root/'summary.csv',summary)
    write_csv(root/'paired_deltas.csv',pairs)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    cfg=read_json('config.json')
    root=Path(cfg['output'])
    progress=root/'progress.json'
    while not progress.exists():
        if not args.watch:
            raise RuntimeError('Run training or use --watch.')
        if Path('training.log').exists() and ('Traceback' in Path('training.log').read_text()):
            raise RuntimeError('Training failed before publishing predictions.')
        time.sleep(5)
    with np.load(root/'split_indices.npz',allow_pickle=False) as s:
        ids=s['test']
    baseline=read_json(BASE/'config.json')
    truth=np.load(Path(baseline['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    init(ids,truth)
    verify(root)
    cache={}
    shards=root/'metric_cache'
    shards.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=cfg['metric_workers']) as worker:
        while True:
            design=read_json(progress)
            files=list(dict.fromkeys(r['prediction'] for r in design['rows']))
            new=[]
            for path in files:
                if path in cache:
                    continue
                key=hashlib.sha256(path.encode()).hexdigest()
                saved=shards/f'{key}.json'
                if saved.exists():
                    cache[path]=read_json(saved)
                else:
                    new.append((path,saved))
            for (path,saved),values in zip(new,worker.map(calculate,[p for p,_ in new],chunksize=2)):
                cache[path]=values
                write_json(saved,values)
            if new:
                print(f'Scored {len(cache)} unique predictions; {len(design["rows"])} condition / seed rows visible',flush=True)
            if design['complete']:
                break
            if not args.watch:
                break
            if 'Traceback' in Path('training.log').read_text():
                raise RuntimeError('Training failed before publishing all predictions.')
            if not new:
                time.sleep(5)
    result=[{**{k:v for k,v in r.items() if k!='prediction'},**cache[r['prediction']]} for r in design['rows']]
    groups=aggregate(root,result)
    write_json(root/'evaluation_complete.json',dict(total_rows=len(result),groups=len(groups),
                                                     full_training_manifest=design['complete'],unique_predictions=len(cache)))


if __name__=='__main__':
    main()
