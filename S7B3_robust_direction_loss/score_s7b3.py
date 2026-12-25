"""Evaluate frozen S7-B3 outputs. Geometry labels are restricted to offline diagnostics."""
from pathlib import Path
import time
import numpy as np
import torch
from train_s7b3 import (ROOT,CFG,STATES,MASKS,SEEDS,BASE,OLD,LOSSES,penalty,
                        read_npz,read_json,csv_rows,csv_write,write_json)
from evaluate_s7b1 import calculate,init,METRICS
from direction import DirectionLoss


def geometric_inputs(ids):
    base=read_json(BASE/'config.json')
    s5a=(BASE/base['s5a_dir']).resolve()
    ref=read_npz(s5a/'run01/truth_eval.npz')
    geo=read_json(s5a/'geometry_s1_snapshot.json')
    rotate=np.array(read_json(s5a/'run01/alignment.json')['legacy_rotation'])
    ctr=np.array([v['center_m'] for v in geo['aps']])
    axes=np.array([[v['right'],v['up']] for v in geo['aps']])
    axes/=np.linalg.norm(axes,axis=-1,keepdims=True)
    delta=ref['ue_xyz_m'][ids,None]-ctr
    true_q=np.einsum('nac,ac->na',delta/np.linalg.norm(delta,axis=-1,keepdims=True),axes[:,0]).clip(-1,1)
    ctr[:,:2]=ctr[:,:2]@rotate
    axes[:,:,:2]=axes[:,:,:2]@rotate
    truth=np.load(Path(base['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    np.testing.assert_allclose(ref['ue_xyz_m'][ids,:2]@rotate,truth,atol=1e-6)
    return truth,true_q,DirectionLoss(ctr,axes,np.zeros((4,2)),base['height_m'])


def observations(state,screen,ids):
    folder=OLD/'homogeneous' if state in ('measured','snr0') else OLD
    obs=read_npz(folder/'inputs/direction_observations.npz')
    bag=read_npz(folder/'masks.npz')
    np.testing.assert_array_equal(obs['test'],ids)
    i=bag['states'].tolist().index(state)
    candidate=read_json(folder/'selection.json')['formal'][screen]
    return obs['q_h'][i,ids],bag['masks'][i,bag['candidates'].tolist().index(candidate),ids]


def diagnose(xy,target,active,flag,geo,kind,c):
    xy=torch.tensor(xy,dtype=torch.float64,requires_grad=True)
    q=geo.project(xy)[:,:,0]
    r=q-torch.as_tensor(target)
    f=penalty(r,kind,c)
    g=torch.autograd.grad(f.sum(),r,retain_graph=True)[0]
    spatial=[]
    for j in range(4):
        v=torch.autograd.grad(f[:,j].sum(),xy,retain_graph=True)[0]
        spatial.append(v.detach().numpy())
    vec=np.stack(spatial,axis=1)
    absr=np.abs(r.detach().numpy())[active]
    bad=flag[active]
    loss=f.detach().numpy()[active]
    grad=np.abs(g.detach().numpy())[active]
    norms=np.linalg.norm(vec[active],axis=-1)
    assert np.isfinite(loss).all() and np.isfinite(grad).all()
    result=dict(n=len(absr),mean_abs=float(absr.mean()),rms=float(np.sqrt((absr**2).mean())),
                median=float(np.median(absr)),p90=float(np.percentile(absr,90)),p95=float(np.percentile(absr,95)),
                p99=float(np.percentile(absr,99)),avg_loss=float(loss.mean()),abs_grad=float(grad.mean()),
                grad_xy=float(norms.mean()),max_abs_grad=float(grad.max()))
    for tag,ix in [('tail',absr>CFG['outlier_cos']),('angle',bad)]:
        result[tag+'_rate']=float(ix.mean())
        result[tag+'_observations']=int(ix.sum())
        for k,x in [('loss',loss),('grad',grad),('xy',norms)]:
            result[f'{tag}_{k}_share']=float(x[ix].sum()/x.sum())
            result[f'{tag}_{k}_mean']=float(x[ix].mean()) if ix.any() else None
        batch=np.where(active[...,None],vec,0)
        mag=np.linalg.norm(batch.sum(axis=1),axis=1).sum()
        component=np.where((active&flag if tag=='angle' else active&(np.abs(r.detach().numpy())>CFG['outlier_cos']))[...,None],batch,0)
        result[tag+'_vector_ratio']=float(np.linalg.norm(component.sum(axis=1),axis=1).sum()/max(mag,1e-10))
    return result,absr


def evaluate():
    design=read_json(ROOT/'locked.json')
    assert not design['test_used']
    rows=csv_rows(ROOT/'formal_manifest.csv')
    assert len(rows)==72
    ids=read_npz(ROOT/'split_indices.npz')['test']
    truth,q_true,geo=geometric_inputs(ids)
    init(ids,truth)
    scores,diagnostics,residuals,health=[],[],{},[]
    cached=ROOT/'test_cache'
    cached.mkdir(exist_ok=True)
    for state in STATES:
        gates={m:observations(state,m,ids) for m in MASKS}
        for screen in MASKS:
            target,w=gates[screen]
            assert np.isfinite(target).all() and np.max(np.abs(target))<=1
            err=np.rad2deg(np.abs(np.arcsin(q_true)-np.arcsin(target.astype(float))))
            bad=(err>CFG['diagnostic_angle_deg'])
            new=w & ~gates['Uniform'][1]
            for group,sel in [('selected',w),('added_over_uniform',new),('removed_from_uniform',gates['Uniform'][1]&~w)]:
                health.append(dict(state=state,screen=screen,group=group,observations=int(sel.sum()),
                           coverage=float(sel.mean()),record_ge2=float((sel.sum(1)>=2).mean()),
                           angle_MAE=float(err[sel].mean()) if sel.any() else None,
                           wrong_fraction=float(bad[sel].mean()) if sel.any() else None))
            for row in (r for r in rows if r['state']==state and r['screen']==screen):
                kind,seed=row['kind'],int(row['seed'])
                pred=Path(row['prediction'])
                saved=cached/f'{state}_{screen}_{kind}_{seed}.json'
                if not saved.exists():
                    write_json(saved,calculate(pred))
                values=read_json(saved)
                assert all(np.isfinite(values[k]) for k in METRICS)
                data=read_npz(pred)
                np.testing.assert_array_equal(ids,data['index'])
                xy=data['xy']
                e=np.linalg.norm(xy-truth,axis=1)
                np.testing.assert_allclose([e.mean(),np.percentile(e,95)],[values['MDE'],values['P95']],atol=1e-6)
                logged=csv_rows(pred.parent/'gradients.csv')
                scores.append(dict(**row,**values,mirror=int(values['orientation']=='reflected'),
                                   grad_h_first=float(logged[0]['grad_h']),grad_h_last=float(logged[-1]['grad_h'])))
                for k,c in design['scales'].items():
                    if kind!='MSE' and k!=kind:
                        continue
                    info,errors=diagnose(xy,target,w,bad,geo,k,c)
                    for mode in (['own','fixed_MSE'] if k==kind=='MSE' else ['fixed_MSE' if kind=='MSE' else 'own']):
                        diagnostics.append(dict(state=state,screen=screen,seed=seed,mode=mode,kind=k,scale=c,**info))
                    if k==kind:
                        residuals[f'{state}__{screen}__{kind}__{seed}']=errors.astype(np.float32)
            print(state,screen,len(scores),'scores',flush=True)
            csv_write(ROOT/'per_seed_metrics.csv',scores)
    np.savez_compressed(ROOT/'absolute_residuals.npz',**residuals)
    csv_write(ROOT/'observation_health.csv',health)
    csv_write(ROOT/'residual_gradients.csv',diagnostics)
    total,pairs=[],[]
    for s in STATES:
        for m in MASKS:
            group=[r for r in scores if r['state']==s and r['screen']==m]
            for k in LOSSES:
                sub=sorted((r for r in group if r['kind']==k),key=lambda r:r['seed'])
                ref=sorted((r for r in group if r['kind']=='MSE'),key=lambda r:r['seed'])
                assert [int(r['seed']) for r in sub]==SEEDS
                out=dict(state=s,screen=m,kind=k,scale=sub[0]['scale'],mirrors=sum(r['mirror'] for r in sub),
                         mirror_rate=np.mean([r['mirror'] for r in sub]),collapsed=sum(r['collapsed'] for r in sub))
                for f in METRICS:
                    v=[r[f] for r in sub]
                    out[f+'_mean']=np.mean(v)
                    out[f+'_sd']=np.std(v,ddof=1)
                total.append(out)
                for a,b in zip(sub,ref):
                    assert a['mask_sha256']==b['mask_sha256'] and a['triplets']==b['triplets']
                    pairs.append(dict(state=s,screen=m,kind=k,seed=a['seed'],delta_MDE=a['MDE']-b['MDE'],
                                      delta_P95=a['P95']-b['P95'],baseline_MDE=b['MDE'],MDE=a['MDE']))
    csv_write(ROOT/'summary.csv',total)
    csv_write(ROOT/'paired_vs_mse.csv',pairs)
    write_json(ROOT/'evaluation_complete.json',dict(metrics=len(scores),diagnostics=len(diagnostics),
               predictions_verified=len(residuals),test_used_for_selection=False))


if __name__=='__main__':
    while not (ROOT/'training_complete.json').exists():
        time.sleep(8)
    evaluate()
