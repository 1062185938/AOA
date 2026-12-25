"""Lock CSI-only cutoffs on train, select on validation, and report paired test coverage."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path('../S6A_quality_diagnosis').resolve()))
from analyze_s6a import geometric_q, read_json, read_npz, write_csv


SCORES=('product','r_sub','r_pair')
CURVE_FRACTIONS=(.001,.002,.005,.01,.02,.03,.05,.075,.10,.125,.15,.20,.25,.30,
                 .35,.40,.50,.60,.70,.80,.90,1.)


def score_arrays(sub,pair):
    return {'product':sub*pair, 'r_sub':sub, 'r_pair':pair}


def calibrate(d,cfg,metadata):
    conditions=d['conditions'].tolist()
    train=d['train']
    pool=[conditions.index(c) for c in cfg['lower_gate_reference']]
    ref_sub=d['mean_r_sub'][pool][:,train]
    ref_pair=d['r_pair'][pool][:,train]
    levels={}
    for q in cfg['lower_gate_quantiles']:
        low_q=min(float(np.quantile(ref_sub,q,method='higher')),.899)
        pair_q=min(float(np.quantile(ref_pair,q,method='higher')),.799)
        levels[f'L{int(round(100*q)):02d}']=[low_q,pair_q]
    thresholds={}
    for ci,c in enumerate(conditions):
        if metadata['states'][c]['family']!='main':
            continue
        scores=score_arrays(d['mean_r_sub'][ci,train],d['r_pair'][ci,train])
        thresholds[c]={name:{f'{int(round(k*100)):02d}':float(np.quantile(s,1-k,method='higher'))
                             for k in cfg['rank_fractions']} for name,s in scores.items()}
    return dict(lower_levels=levels,score_thresholds=thresholds,training_records=len(train),
                lower_reference=cfg['lower_gate_reference'],uses_ue=False)


def methods(d,ci,ids,cutoffs,source_name):
    sub,pair=d['mean_r_sub'][ci,ids],d['r_pair'][ci,ids]
    yield 'ALL','all',np.ones_like(sub,dtype=bool),None,None,None
    yield 'U2','fixed',d['u2'][ci,ids],None,.90,.80
    for label,(x,y) in cutoffs['lower_levels'].items():
        yield label,'fixed_lower',(sub>=x)&(pair>=y),None,x,y
    for score,val in score_arrays(sub,pair).items():
        for percent,t in cutoffs['score_thresholds'][source_name][score].items():
            yield f'{score}_top{percent}','train_rank_cutoff',val>=t,int(percent)/100,t,None


def stats(mask,dq,dtheta,good_angle):
    selected=dtheta[mask]
    cosine=dq[mask]
    count=mask.sum(axis=1)
    accurate=(mask&(dtheta<=good_angle)).sum(axis=1)
    return dict(ap_observations=len(selected),ap_coverage=float(mask.mean()),
                records_ge1=int((count>=1).sum()), records_ge2=int((count>=2).sum()),
                record_ge1_ratio=float((count>=1).mean()),record_ge2_ratio=float((count>=2).mean()),
                record_accurate_ge1_ratio=float((accurate>=1).mean()),
                record_accurate_ge2_ratio=float((accurate>=2).mean()),
                q_mae=float(cosine.mean()) if len(cosine) else None,
                q_p95=float(np.percentile(cosine,95)) if len(cosine) else None,
                projection_mae_deg=float(selected.mean()) if len(selected) else None,
                projection_p95_deg=float(np.percentile(selected,95)) if len(selected) else None,
                fraction_selected_accurate=float((selected<=good_angle).mean()) if len(selected) else None)


def scheme_name(state,spec):
    return state if spec['family']=='main' else f"snr{spec['db']}"


def validate(d,cutoffs,meta,cfg,qtrue):
    ids=d['validation']
    q=qtrue[None,ids]
    estimate=d['q_h'][:,ids]
    dq=np.abs(estimate-q)
    dtheta=np.degrees(np.abs(np.arcsin(estimate.astype(np.float64))-np.arcsin(q)))
    rows,locked=[],{}
    conditions=d['conditions'].tolist()
    for state in cfg['main_conditions']:
        ci=conditions.index(state)
        candidates=[]
        for name,group,mask,p,t0,t1 in methods(d,ci,ids,cutoffs,state):
            row=dict(condition=state,policy=name,family=group,nominal_fraction=p,cutoff_a=t0,cutoff_b=t1,
                     **stats(mask,dq[ci],dtheta[ci],cfg['accurate_angle_deg']))
            enough=row['ap_observations']>=cfg['validation_min_observations']
            passes=bool(enough and row['projection_mae_deg']<=cfg['validation_max_angle_mae_deg'] and
                        row['projection_p95_deg']<=cfg['validation_max_angle_p95_deg'])
            row['meets_accuracy']=int(passes)
            rows.append(row)
            if name!='ALL' and enough:
                candidates.append(row)
        admissible=[r for r in candidates if r['meets_accuracy']]
        if admissible:
            pick=max(admissible,key=lambda r:(r['records_ge2'],r['records_ge1'],r['ap_observations'],
                                              -r['projection_mae_deg'],-r['projection_p95_deg']))
        else:
            pick=min(candidates,key=lambda r:(r['projection_mae_deg'],r['projection_p95_deg'],-r['records_ge2']))
        locked[state]=pick
    return rows,locked


def distribution(data):
    q=np.percentile(data,[5,25,50,75,95])
    return dict(observations=len(data),mean=float(np.mean(data)),std=float(np.std(data)),
                p05=float(q[0]),p25=float(q[1]),median=float(q[2]),p75=float(q[3]),p95=float(q[4]))


def quantiles(d,dq,angle):
    out=[]
    arrays={'R_sub':d['mean_r_sub'],'R_pair':d['r_pair'],'abs_q_error':dq,'abs_projection_error_deg':angle}
    for ci,c in enumerate(d['conditions']):
        for split in ('train','validation','test'):
            ids=d[split]
            for key,x in arrays.items():
                v=x[ci,ids]
                out.append(dict(condition=c,split=split,ap='all',metric=key,**distribution(v.ravel())))
                if split=='test':
                    for a,ap in enumerate('ABCD'):
                        out.append(dict(condition=c,split=split,ap=ap,metric=key,**distribution(v[:,a])))
    return out


def top_mask(shape,order,k):
    mask=np.zeros(np.prod(shape),bool)
    mask[order[:k]]=True
    return mask.reshape(shape)


def ranked_evaluation(condition,rank_orders,locked_masks,dq,angle,cfg):
    curves,matched=[],[]
    size=dq.size
    for score,order in rank_orders.items():
        for p in CURVE_FRACTIONS:
            k=max(1,int(round(size*p)))
            mask=top_mask(dq.shape,order,k)
            curves.append(dict(condition=condition,score=score,target_fraction=p,
                               **stats(mask,dq,angle,cfg['accurate_angle_deg'])))
    for name,family,mask,*_ in locked_masks:
        if family not in ('fixed','fixed_lower') or not mask.any():
            continue
        k=int(mask.sum())
        matched.append(dict(condition=condition,fixed_policy=name,method=name,
                            **stats(mask,dq,angle,cfg['accurate_angle_deg'])))
        for score,order in rank_orders.items():
            candidate=top_mask(dq.shape,order,k)
            matched.append(dict(condition=condition,fixed_policy=name,method=score,
                                **stats(candidate,dq,angle,cfg['accurate_angle_deg'])))
    return curves,matched


def spatial(mask,angle,assign,centers,sizes,cfg):
    good=cfg['accurate_angle_deg']
    mins=cfg['reported_region_min_records']
    criterion=cfg['region_coverage_reference']
    eligible=sizes>=mins
    active=mask.sum(axis=1)
    accurate=(mask&(angle<=good)).sum(axis=1)
    bins=len(sizes)
    n1=np.bincount(assign,weights=active>=1,minlength=bins)
    n2=np.bincount(assign,weights=active>=2,minlength=bins)
    a1=np.bincount(assign,weights=accurate>=1,minlength=bins)
    a2=np.bincount(assign,weights=accurate>=2,minlength=bins)
    counts=np.bincount(assign,weights=active,minlength=bins)
    record_coverage=n1/sizes
    accurate_coverage=a1/sizes
    sel=np.bincount(assign,weights=(mask*angle).sum(axis=1),minlength=bins)
    details=[]
    for i,center in enumerate(centers):
        details.append(dict(cell=i,center_x_m=float(center[0]),center_y_m=float(center[1]),records=int(sizes[i]),
                            selected_ap_obs=int(counts[i]),ap_coverage=float(counts[i]/(4*sizes[i])),
                            records_ge1=int(n1[i]),records_ge2=int(n2[i]),
                            record_ge1_ratio=float(record_coverage[i]),record_ge2_ratio=float(n2[i]/sizes[i]),
                            record_accurate_ge1_ratio=float(accurate_coverage[i]),record_accurate_ge2_ratio=float(a2[i]/sizes[i]),
                            projection_mae_deg=float(sel[i]/counts[i]) if counts[i] else None))
    summary=dict(populated_cells=int(eligible.sum()),cells_any_selected=int((eligible&(n1>0)).sum()),
                 cells_selected_ge_reference=int((eligible&(record_coverage>=criterion)).sum()),
                 cells_accurate_ge_reference=int((eligible&(accurate_coverage>=criterion)).sum()),
                 cells_with_two_accurate=int((eligible&(a2>0)).sum()))
    return details,summary


def test_all(root,d,meta,cfg,cutoffs,locked,q_true,xyz):
    ids=d['test']
    angle=np.degrees(np.abs(np.arcsin(d['q_h'].astype(np.float64))-np.arcsin(q_true)))
    dq=np.abs(d['q_h']-q_true)
    bins=cfg['region_size_m']
    cells,assign,sizes=np.unique(np.floor(xyz[ids,:2]/bins).astype(int),axis=0,return_inverse=True,return_counts=True)
    centers=(cells+.5)*bins
    all_rows,ap_rows,regions,spatial_summary,rank_results,matched_results=[],[],[],[],[],[]
    selected_masks=[]
    for ci,c in enumerate(d['conditions']):
        spec=meta['states'][c]
        source=scheme_name(c,spec)
        selected_name=locked[source]['policy']
        options=list(methods(d,ci,ids,cutoffs,source))
        rank={k:np.argsort(-v.ravel(),kind='stable')
              for k,v in score_arrays(d['mean_r_sub'][ci,ids],d['r_pair'][ci,ids]).items()}
        y,z=dq[ci,ids],angle[ci,ids]
        for name,family,mask,p,t0,t1 in options:
            common=dict(condition=c,nominal_db=spec['db'],noise_seed=spec['noise_seed'],policy=name,
                        family=family,locked=int(name==selected_name))
            all_rows.append(dict(**common,target_fraction=p,cutoff_a=t0,cutoff_b=t1,
                                 **stats(mask,y,z,cfg['accurate_angle_deg'])))
            if name==selected_name:
                selected_masks.append(mask.copy())
            for a,ap in enumerate('ABCD'):
                ap_rows.append(dict(**common,ap=ap,**stats(mask[:,a:a+1],y[:,a:a+1],z[:,a:a+1],cfg['accurate_angle_deg'])))
            details,overview=spatial(mask,z,assign,centers,sizes,cfg)
            regions.extend(dict(**common,**r) for r in details)
            spatial_summary.append(dict(**common,**overview))
        r,m=ranked_evaluation(c,rank,options,y,z,cfg)
        rank_results.extend(r)
        matched_results.extend(m)
        print(f'{c}: frozen gates, paired coverage and spatial analysis complete',flush=True)
    for name,entries in [('test_summary',all_rows),('test_by_ap',ap_rows),('test_regions',regions),
                         ('spatial_summary',spatial_summary),('risk_coverage',rank_results),('matched_coverage',matched_results),
                         ('distributions',quantiles(d,dq,angle))]:
        write_csv(root/f'{name}.csv',entries)
    np.savez_compressed(root/'locked_test_observations.npz',conditions=d['conditions'],test=ids,
                        xyz=xyz[ids], cell_index=assign, cell_centers=centers, cell_records=sizes,
                        projection_error_deg=angle[:,ids].astype(np.float32), q_error=dq[:,ids].astype(np.float32),
                        q_true=q_true[ids],chosen=np.stack(selected_masks), u2=d['u2'][:,ids])
    return dict(test_records=len(ids),conditions=len(d['conditions']),policy_rows=len(all_rows),
                regions=len(cells),populated_regions=int((sizes>=cfg['reported_region_min_records']).sum()),
                test_used_to_select_cutoffs_or_policies=False,models_trained=0)


def main():
    cfg=read_json('config.json')
    root=Path(cfg['output'])
    meta=read_json(root/'preparation.json')
    d=read_npz(root/'direction_observations.npz')
    assert meta['exact_s6c_split'] and not meta['truth_used']
    assert len(d['train'])==10676 and len(d['validation'])==2669 and len(d['test'])==3336
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not np.intersect1d(d[a],d[b]).size
    cutoffs=calibrate(d,cfg,meta)
    (root/'train_cutoffs.json').write_text(json.dumps(cutoffs,indent=2)+'\n',encoding='utf-8')
    s6c=read_json(Path(cfg['s6c_dir'])/'config.json')
    settings=read_json(Path(s6c['source'])/'config.json')
    q=geometric_q(d,settings)
    source=read_npz(Path(settings['s5a_dir'])/'run01/truth_eval.npz')
    np.testing.assert_array_equal(source['stride5_index'],d['stride5_index'])
    v,locked=validate(d,cutoffs,meta,cfg,q)
    write_csv(root/'validation_policies.csv',v)
    (root/'locked_plan.json').write_text(json.dumps(locked,indent=2)+'\n',encoding='utf-8')
    result=test_all(root,d,meta,cfg,cutoffs,locked,q,source['ue_xyz_m'])
    (root/'analysis_complete.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':
    main()
