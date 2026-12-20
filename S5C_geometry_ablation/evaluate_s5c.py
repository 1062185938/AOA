"""Evaluate S5-C with the saved S5-B evaluator and pair against archived test results."""

import csv
from itertools import combinations
from pathlib import Path
import time

import numpy as np

from train_s5c import BASE,path_for
from train_s5b import read_json,read_npz,write_csv,write_json
from evaluate_s5b import Evaluator,STRUCTURE,POSITION

COMPARE=(('D2','D7'),('D2','D8'),('D2','D9'),('D7','D9'),('D8','D9'),('P2','D9'),('D6','D9'))
METRICS=(*STRUCTURE,*POSITION[:4])
TERMS=('total','triplet','bilateration','box','h')


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def mean_sd(items):
    x=[v for v in items if v is not None and np.isfinite(v)]
    return (float(np.mean(x)) if x else None,float(np.std(x,ddof=1)) if len(x)>1 else None,len(x))


def mirror(x,y):
    if not np.isfinite(x).all():
        return 'undefined',None,None
    x,y=x.astype(np.float64),y.astype(np.float64)
    cov=(x-x.mean(0)).T@(y-y.mean(0))
    sv=np.linalg.svd(cov,compute_uv=False)
    ratio=float(sv[-1]/sv[0]) if sv[0]>0 else 0.
    det=float(np.linalg.det(cov))
    tag=('reflected' if det<0 else 'same') if ratio>1e-8 and det!=0 else 'undefined'
    return tag,det,ratio


def path_for_any(root,old,method,seed):
    return root/'formal'/method/f'seed{seed}' if method in ('D7','D8','D9') else path_for(old,method,seed)


def check_initial_and_loss(root,old,design,groups,seeds):
    checks=[]
    for label,(b,box) in groups.items():
        for seed in seeds:
            path=root/'formal'/label/f'seed{seed}'
            status=read_json(path/'train_status.json')
            snap={m:rows(path_for(old,m,seed)/'gradients.csv')[0] for m in ('D2','P2')}
            paired=read_json(path_for(old,'D2',seed)/'train_status.json')
            assert status['epoch1_triplets_sha256']==paired['epoch1_triplets_sha256']
            assert (status['epochs_completed'],status['steps'],status['seed'],status['lambda_h'])==(100,134,seed,5)
            curve=rows(path/'loss.csv')
            assert [int(r['epoch']) for r in curve]==list(range(1,101))
            losses=np.asarray([[float(r[k]) for k in TERMS] for r in curve])
            expected=losses[:,1]+b*losses[:,2]+box*losses[:,3]+5*losses[:,4]
            np.testing.assert_allclose(losses[:,0],expected,atol=1e-6,rtol=1e-5,equal_nan=True)
            g=rows(path/'gradients.csv')[0]
            d={k:float(g[k])-float(snap[m][k]) for m,names in [('D2',('triplet','h')),('P2',('bilateration','box'))]
               for t in names for k in (t,f'grad_{t}')}
            np.testing.assert_allclose(list(d.values()),0,atol=1e-5)
            checks.append(dict(method=label,seed=seed,first_batch_max_abs_term_grad_difference=max(map(abs,d.values())),
                               max_epoch_weighted_sum_difference=float(np.nanmax(np.abs(losses[:,0]-expected))),
                               weighted_triplet_count=1,epoch1_hash=status['epoch1_triplets_sha256']))
    write_csv(root/'loss_parity.csv',checks)


def gather(root,old,cfg,controls,seeds,groups):
    ev=Evaluator(cfg,root)
    scores=[];by_ap=[];errors={};pred={};orientations=[]
    for method in (*controls,*groups):
        p_scores=[];p_errors=[];p_pred=[]
        for seed in seeds:
            path=path_for_any(root,old,method,seed)
            tag='b2' if method=='B2' else 'base'
            out=read_json(path/f'test_{tag}.json') if method in controls else ev.result(path,'position')
            d=read_npz(path/f'test_{tag}.npz')
            np.testing.assert_array_equal(d['stride5_index'],ev.ids)
            np.testing.assert_array_equal(d['true_xy'],ev.truth)
            np.testing.assert_array_equal(d['qualified_ap_h'],ev.ap_count_h)
            xy=d['predicted_xy']
            if method!='B2':
                np.testing.assert_array_equal(xy,d['raw_network_xy'])
            frame='s5b_B2_train_calibrated' if method=='B2' else ('arbitrary' if method=='B1' else 'raw_absolute')
            orient,det,ratio=mirror(xy,ev.truth) if method!='B1' else ('arbitrary',None,None)
            orientations.append(dict(method=method,seed=seed,frame=frame,orientation=orient,det_cross_cov=det,singular_ratio=ratio))
            error=d.get('position_error_m',np.full(len(ev.truth),np.nan))
            if 'position_error_m' in d:
                np.testing.assert_allclose(error,np.linalg.norm(xy-ev.truth,axis=1),atol=1e-6,rtol=1e-6)
            p_scores.append(dict(method=method,seed=seed,frame=frame,**{k:out[k] for k in METRICS},
                                 reflected=int(orient=='reflected') if orient in ('same','reflected') else None,
                                 collapsed=out['collapsed'],nonfinite_training=out['nonfinite_training']))
            by_ap.extend(dict(method=method,seed=seed,frame=frame,**{k:r[k] for k in ('ap_count','records',*POSITION[:4])})
                         for r in out['groups'] if r['axis']=='H')
            p_errors.append(error);p_pred.append(xy)
        scores.extend(p_scores);errors[method]=np.stack(p_errors);pred[method]=np.stack(p_pred)
        print(f'Scored {method}: {len(p_scores)} seeds',flush=True)
    write_csv(root/'per_seed_scores.csv',scores)
    write_csv(root/'orientation_diagnostic.csv',orientations)
    write_csv(root/'ap_count_by_seed.csv',by_ap)
    np.savez_compressed(root/'predictions_and_errors.npz',methods=list(pred),seeds=seeds,test_index=ev.ids,true_xy=ev.truth,
                        ap_xy=np.load(Path(cfg['data_dir'])/'AP_pos.npy')[:,:2],qualified_h_ap_count=ev.ap_count_h,
                        xy=np.stack(list(pred.values())),error_m=np.stack(list(errors.values())))
    return scores,by_ap


def summarize(root,scores,by_ap):
    result=[];sub=[]
    for m in dict.fromkeys(r['method'] for r in scores):
        data=[r for r in scores if r['method']==m]
        means={f'{k}_{part}':v for k in METRICS for part,v in zip(('mean','sd','n'),mean_sd([r[k] for r in data]))}
        result.append(dict(method=m,frame=data[0]['frame'],seed_count=len(data),**means,
                           mirror_count=sum(r['reflected']==1 for r in data) if m!='B1' else None,
                           mirror_assessed=sum(r['reflected'] is not None for r in data),
                           collapse_count=sum(r['collapsed'] for r in data),
                           nonfinite_training_count=sum(r['nonfinite_training'] for r in data)))
        for n in range(5):
            rr=[r for r in by_ap if r['method']==m and r['ap_count']==n]
            sub.append(dict(method=m,frame=rr[0]['frame'],qualified_ap_count=n,records=rr[0]['records'],**{
                f'{k}_{part}':v for k in POSITION[:4] for part,v in zip(('mean','sd','n'),mean_sd([r[k] for r in rr]))}))
    write_csv(root/'summary_scores.csv',result)
    write_csv(root/'ap_count_summary.csv',sub)
    by={(r['method'],r['seed']):r for r in scores}
    per=[];summary=[]
    for a,b in COMPARE:
        for seed in sorted({r['seed'] for r in scores}):
            x,y=by[a,seed],by[b,seed]
            per.append(dict(reference=a,method=b,seed=seed,
                            **{f'{prefix}_{k}':v for k in METRICS for prefix,v in
                               zip(('reference','comparison','delta'),(x[k],y[k],None if x[k] is None or y[k] is None else y[k]-x[k]))}))
        scoped=[r for r in per if r['reference']==a and r['method']==b]
        pair=dict(reference=a,method=b)
        for k in METRICS:
            vals=[r[f'delta_{k}'] for r in scoped]
            mean,sd,n=mean_sd(vals)
            pair.update({f'{k}_delta_mean':mean,f'{k}_delta_sd':sd,f'{k}_paired_n':n,
                         f'{k}_lower_seeds':sum(v is not None and v<0 for v in vals)})
        summary.append(pair)
    write_csv(root/'paired_by_seed.csv',per)
    write_csv(root/'paired_summary.csv',summary)


def trace(root,old,groups,controls,seeds):
    coefficients={}
    for m in (*controls,*groups):
        plan=old['methods'].get(m)
        b,box=groups.get(m,(1,1) if plan and plan['base']=='P2' else (0,0))
        coefficients[m]=dict(total=1,triplet=1,bilateration=b,box=box,h=5 if m in groups else plan['lambda_h'])
    loss=[];grad=[];conflict=[]
    for m,coeff in coefficients.items():
        for seed in seeds:
            p=path_for_any(root,old,m,seed)
            for r in rows(p/'loss.csv'):
                loss.append(dict(method=m,seed=seed,epoch=int(r['epoch']),**{k:float(r[k]) if coeff[k] else 0. for k in TERMS}))
            for r in rows(p/'gradients.csv'):
                t=dict(method=m,seed=seed,epoch=int(r['epoch']),batch=int(r['batch']))
                grad.append(dict(**t,**{k:float(r['grad_'+k])*coeff[k] if coeff[k] else 0. for k in TERMS}))
                for a,b in combinations(TERMS[1:],2):
                    if coeff[a] and coeff[b] and f'cos_{a}_{b}' in r:
                        value=float(r[f'cos_{a}_{b}'])
                        conflict.append(dict(**t,pair=f'{a}__{b}',cosine=value if np.isfinite(value) else None))
    write_csv(root/'loss_history.csv',loss)
    write_csv(root/'weighted_gradients.csv',grad)
    write_csv(root/'gradient_cosines.csv',conflict)
    s=[]
    for m,pair in dict.fromkeys((r['method'],r['pair']) for r in conflict):
        for name,epochs in [('early',{1}),('middle',{25,50}),('late',{75,100})]:
            vals=[r['cosine'] for r in conflict if r['method']==m and r['pair']==pair and r['epoch'] in epochs]
            mean,sd,n=mean_sd(vals)
            s.append(dict(method=m,pair=pair,phase=name,observed=len(vals),valid=n,mean_cosine=mean,sd_cosine=sd,
                          negative_fraction=sum(v is not None and v<0 for v in vals)/n if n else None))
    write_csv(root/'gradient_conflict_summary.csv',s)


def main():
    cfg=read_json(Path('config.json'))
    root=Path(cfg['output'])
    old=read_json(BASE/'run01/selected_plan.json')
    complete=read_json(root/'training_complete.json')
    assert complete['models']==30
    seeds=cfg['paired_seeds'];groups=cfg['groups'];controls=cfg['controls']
    design=read_json(root/'locked_design.json')
    check_initial_and_loss(root,old,design,groups,seeds)
    scores,by_ap=gather(root,old,design['s5b_config'],controls,seeds,groups)
    summarize(root,scores,by_ap)
    trace(root,old,groups,controls,seeds)
    assert len(scores)==100 and len(by_ap)==500
    write_json(root/'verified.json',dict(new_checkpoints=30,archived_comparisons=70,pair_rows=70,
                                         split_order_exact=True,first_batch_parity=True,
                                         raw_output_verified_except_archived_B2=True,metrics_rows=len(scores)))


if __name__=='__main__':
    main()
