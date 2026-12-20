"""Exhaustive geometry-only positioning. Truth is used for evaluation and G7 only."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry_loss import GROUPS, Geometry, xyz_at


def make_grid(bounds,step):
    x,y=[np.arange(lo+step/2,hi,step) for lo,hi in bounds]
    X,Y=np.meshgrid(x,y)
    return np.column_stack((X.ravel(),Y.ravel())),(len(y),len(x))


def use_group(group,obs,oracle):
    ones=np.ones_like(obs['h_pass'])
    zeros=np.zeros_like(ones)
    if group=='G7':
        return 'cos',np.stack((ones,ones),axis=-1),oracle
    on='exact' if group.endswith('exact') else ('cos' if group in ('G1','G2','G3') else 'far')
    horiz=ones if group in ('G1','G4') else obs['h_pass']
    vert=obs['v_pass'] if group in ('G3','G6','G6_exact') else zeros
    keys=('q_h','q_v') if on=='cos' else ('phase_h','phase_v')
    return on,np.stack((horiz,vert),axis=-1),np.stack([obs[k] for k in keys],axis=-1)


def grid_loss(grid_model,w,t,kind,beta,eps):
    sums=w.sum(axis=1)
    normalize=w/(sums[:,None,:]+eps)
    coeff=normalize.copy()
    coeff[:,:,1]*=beta
    coeff=coeff.astype(np.float32)
    t=t.astype(np.float32)
    if kind=='cos':
        pred,pred2=grid_model
        rows=coeff.reshape(-1,8)@pred2+(-2*coeff*t).reshape(-1,8)@pred
        rows+=(coeff*t*t).sum(axis=(1,2))[:,None]
    else:
        c,s=grid_model
        rows=(coeff.sum(axis=(1,2)))[:,None]-(coeff*np.cos(t)).reshape(-1,8)@c-(coeff*np.sin(t)).reshape(-1,8)@s
    return np.maximum(rows,0)


def fixed_loss(pred,w,target,kind,beta,eps):
    diff=pred-target
    term=diff**2 if kind=='cos' else 1-np.cos(diff)
    loss=(w*term).sum(axis=1)/(w.sum(axis=1)+eps)
    return loss[:,0]+beta*loss[:,1]


def grid_models(g,xyz,kinds):
    result={}
    for kind in kinds:
        p=(g.cosine(xyz) if kind=='cos' else g.phase(xyz,kind)).astype(np.float32).reshape(-1,8).T.copy()
        result[kind]=(p,p*p) if kind=='cos' else (np.cos(p),np.sin(p))
    return result


def solve(g, cfg, observations, truth, height, grid, groups, *, detailed):
    n=len(truth)
    beta,eps=cfg['beta'],cfg['epsilon']
    oracle=g.cosine(truth)
    settings={group:use_group(group,observations,oracle) for group in groups}
    kinds={values[0] for values in settings.values()}
    models=grid_models(g,xyz_at(grid,height),kinds)
    metrics=('position_error_m','minimum_loss','truth_loss','truth_percentile','low_area_m2','low_near_truth',
             'low_far_from_minimum','sigma_min','condition','rear_active_count','mirror_x_loss','rotate_180_loss') if detailed else ('position_error_m','minimum_loss')
    result={key:np.full((len(groups),n),np.nan,dtype=np.float32) for key in metrics}
    result['min_xy']=np.full((len(groups),n,2),np.nan,dtype=np.float32)
    result['active_ap_count']=np.stack([values[1].any(axis=-1).sum(axis=-1) for values in settings.values()])
    result['weight_h']=np.stack([values[1][...,0] for values in settings.values()])
    result['weight_v']=np.stack([values[1][...,1] for values in settings.values()])
    if detailed:
        xy_truth=truth[:,:2]
        mid=(grid.min(axis=0)+grid.max(axis=0))/2
        mx=np.column_stack((2*mid[0]-xy_truth[:,0],xy_truth[:,1]))
        rot=2*mid-xy_truth
        diagnostics={key:{kind:(g.cosine(xyz_at(xy,height)) if kind=='cos' else g.phase(xyz_at(xy,height),kind))
                          for kind in kinds} for key,xy in [('truth_loss',xy_truth),('mirror_x_loss',mx),('rotate_180_loss',rot)]}
    for first in range(0,n,cfg['grid_batch_size']):
        subset=np.arange(first,min(n,first+cfg['grid_batch_size']))
        near=((grid[None,:,0]-truth[subset,0,None])**2+(grid[None,:,1]-truth[subset,1,None])**2)<=cfg['truth_neighborhood_m']**2 if detailed else None
        for j,(group,(kind,w,t)) in enumerate(settings.items()):
            valid=w[subset].any(axis=(1,2))
            ids=subset[valid]
            if not len(ids):
                continue
            loss=grid_loss(models[kind],w[ids],t[ids],kind,beta,eps)
            k_min=loss.argmin(axis=-1)
            minimum=loss[np.arange(len(ids)),k_min]
            pos=grid[k_min]
            result['minimum_loss'][j,ids]=minimum
            result['min_xy'][j,ids]=pos
            result['position_error_m'][j,ids]=np.linalg.norm(pos-truth[ids,:2],axis=-1)
            if not detailed:
                continue
            for key,model in diagnostics.items():
                result[key][j,ids]=fixed_loss(model[kind][ids],w[ids],t[ids],kind,beta,eps)
            truth_loss=result['truth_loss'][j,ids]
            low=loss<=minimum[:,None]+cfg['low_loss_delta']
            result['truth_percentile'][j,ids]=100*(loss<=truth_loss[:,None]+1e-7).mean(axis=-1)
            result['low_area_m2'][j,ids]=low.sum(axis=-1)*cfg['grid_step_m']**2
            result['low_near_truth'][j,ids]=(low&near[valid]).any(axis=-1)
            far=((grid[None,:,0]-pos[:,0,None])**2+(grid[None,:,1]-pos[:,1,None])**2)>cfg['ambiguity_radius_m']**2
            result['low_far_from_minimum'][j,ids]=(low&far).any(axis=-1)
            xyz=xyz_at(pos,height)
            jac=(g.jacobian(xyz)*w[ids][...,None]).reshape(-1,8,2)
            sv=np.linalg.svd(jac,compute_uv=False)
            result['sigma_min'][j,ids]=sv[:,1]
            result['condition'][j,ids]=np.divide(sv[:,0],sv[:,1],out=np.full(len(sv),np.inf),where=sv[:,1]>1e-10)
            behind=(g.vec(xyz)*g.front).sum(axis=-1)<0
            result['rear_active_count'][j,ids]=(behind&w[ids].any(axis=-1)).sum(axis=-1)
    return result


def select_examples(obs):
    h,v=obs['h_pass'].sum(axis=-1),obs['v_pass'].sum(axis=-1)
    is_test=obs['stride5_s3_split']==2
    result=[]
    for label,rule in [('one_horizontal',(h==1)&(v==0)),('multiple_horizontal',(h>=2)&(v==0)),
                       ('dual_axis',(h>=2)&(v>=1)),('only_vertical',(h==0)&(v>=1)),
                       ('endfire_flag',(obs['endfire_h']&obs['h_pass']).any(axis=-1))]:
        matched=np.flatnonzero(is_test&rule)
        if len(matched):
            result.append((label,int(matched[0])))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--only-heatmaps',action='store_true',help='Render selected grid surfaces after a completed bulk scan')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    spec=json.loads(args.config.with_name('geometry_s1_snapshot.json').read_text())
    with np.load(args.out/'observations.npz',allow_pickle=False) as p:
        obs={key:p[key] for key in p.files}
    g=Geometry(spec,obs['frequency_hz'],cfg['epsilon'])
    padding=cfg['grid_ap_padding_m']
    bounds=np.column_stack((np.floor(g.center[:,:2].min(axis=0))-padding,np.ceil(g.center[:,:2].max(axis=0))+padding))
    height=cfg['height_m']
    grid,shape=make_grid(bounds,cfg['grid_step_m'])
    g.check_frequency_equivalence(xyz_at(grid[::1171],height))
    with np.load(args.out/'truth_eval.npz',allow_pickle=False) as p:
        np.testing.assert_array_equal(p['stride5_index'],obs['stride5_index'])
        truth=p['ue_xyz_m']
    if not args.only_heatmaps:
        result=solve(g,cfg,obs,truth,height,grid,GROUPS,detailed=True)
        np.savez_compressed(args.out/'per_record_grid.npz',groups=GROUPS,truth_xy=truth[:,:2],**result)
        print(f'Primary grid completed: {len(grid):,} cells, {len(truth):,} records',flush=True)
        sensitivity=[]
        tested=('G1','G2','G3','G4','G5','G6','G7')
        for alt in (height,*cfg['height_sensitivity_m']):
            if alt==height:
                values={key:result[key][:len(tested)] for key in ('position_error_m','minimum_loss')}
            else:
                values=solve(g,cfg,obs,truth,alt,grid,tested,detailed=False)
            sensitivity.append({key:values[key] for key in ('position_error_m','minimum_loss')})
            print(f'Height evaluated: {alt:.2f} m',flush=True)
        np.savez_compressed(args.out/'height_sensitivity.npz',height_m=[height,*cfg['height_sensitivity_m']],groups=tested,
            **{key:np.stack([a[key] for a in sensitivity]) for key in sensitivity[0]})
    examples=select_examples(obs)
    fine,fs=make_grid(bounds,cfg['fine_step_m'])
    fine_models=grid_models(g,xyz_at(fine,height),('cos','far','exact'))
    all_heat=np.full((len(examples),len(GROUPS),len(fine)),np.nan,dtype=np.float32)
    beta,eps=cfg['beta'],cfg['epsilon']
    oracle=g.cosine(truth)
    for num,(_,i) in enumerate(examples):
        for j,group in enumerate(GROUPS):
            kind,w,t=use_group(group,obs,oracle)
            if w[i].any():
                all_heat[num,j]=grid_loss(fine_models[kind],w[i:i+1],t[i:i+1],kind,beta,eps)[0]
    np.savez_compressed(args.out/'heatmaps.npz',grid=fine,grid_shape=fs,groups=GROUPS,
        examples=np.array([tag for tag,i in examples]),stride5_indices=[i for tag,i in examples],loss=all_heat)
    meta=dict(grid_bounds_m=bounds.tolist(),grid_shape=shape,grid_cells=len(grid),grid_step_m=cfg['grid_step_m'],
              construction='floor/ceil of S1 AP envelope plus fixed 3 m each side in Cartesian axes',examples=examples,
              outside_grid_truth_for_evaluation=int(((truth[:,:2]<bounds[:,0])|(truth[:,:2]>bounds[:,1])).any(axis=1).sum()),
              full_frequency_equivalence_checked=True)
    (args.out/'grid_definition.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)


if __name__=='__main__':
    main()
