"""Evaluate CSI-only estimates and select vertical quality gates on validation only."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from estimate_s4 import array_inputs, direction, read_json


APS='ABCD'


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores(values):
    data=np.asarray(values).ravel()
    data=data[np.isfinite(data)].astype(np.float64)
    if not data.size:
        return dict(n=0,mae=None,rmse=None,median_abs=None,p95=None,lt5=None,lt10=None,lt15=None,lt20=None)
    absolute=np.abs(data)
    median,p95=np.percentile(absolute,[50,95])
    return dict(n=len(data),mae=float(absolute.mean()),rmse=float(np.sqrt((data**2).mean())),
                median_abs=float(median),p95=float(p95),**{f'lt{i}':float((absolute<i).mean()) for i in (5,10,15,20)})


def signed_error(pred, ref):
    delta=np.deg2rad(pred-ref)
    return np.rad2deg(np.arctan2(np.sin(delta),np.cos(delta)))


def project(u):
    return np.rad2deg(np.arcsin(np.clip(u,-1,1)))


def direction_errors(pred, ref):
    angle=lambda x: (np.rad2deg(np.arctan2(x[...,1],x[...,0])),
                     np.rad2deg(np.arctan2(x[...,2],np.hypot(x[...,0],x[...,1]))))
    yaw,elev=angle(pred)
    true_yaw,true_elev=angle(ref)
    return {'global_azimuth_deg':signed_error(yaw,true_yaw),'global_elevation_deg':elev-true_elev,
            'direction_3d_deg':np.rad2deg(np.arctan2(np.linalg.norm(np.cross(pred,ref),axis=-1),np.sum(pred*ref,axis=-1)))}


def gate_mask(data,key_thresholds):
    base=np.ones_like(data['h_r_pair'],dtype=bool)
    for quality,limit in key_thresholds.items():
        if limit is not None:
            base &= data[quality]>=limit
    return base


def ap_coverage(mask):
    counts=np.bincount(mask.sum(axis=1),minlength=5)
    return dict(records=len(mask),ap_kept=int(mask.sum()),ap_coverage=float(mask.mean()),
                **{f'fraction_{i}_ap':float(n/len(mask)) for i,n in enumerate(counts)})


def select_vertical_gate(cfg,data,base,split,angle_error):
    validation=split==1
    names=('v_mean_r_sub','v_r_pair','v_snr')
    limits=cfg['vertical_candidates']
    minimum=cfg['validation_min_retention_of_s3_gate']
    baseline_views=int(base[validation].sum())
    rows=[]
    for values in itertools.product(*(limits[k] for k in names)):
        proposed=dict(zip(names,values))
        candidate=base&gate_mask(data,proposed)
        kept=candidate[validation]
        fraction=int(kept.sum())/baseline_views
        rows.append(dict(**proposed,retained_fraction_of_validation_s3_gate=fraction,
                         meets_validation_minimum=fraction>=minimum,**ap_coverage(kept),**scores(angle_error[validation][kept])))
    eligible=[row for row in rows if row['meets_validation_minimum'] and row['n']]
    best=min(eligible,key=lambda row:(row['p95'],row['mae'],-row['ap_kept']))
    picked={k:best[k] for k in names}
    return rows,picked,best


def score_rows(data,reference,mask_by_method,scopes,front_zero,direction_truth):
    projection_rows,global_rows=[],[]
    for model,suffix in [('subcarrier',''),('center','_center')]:
        methods=[('M1','fixed_P_all','h',data[f'm1_u_h{suffix}'])]
        methods.extend(('M1',f'fixed_P{i+1}','h',data[f'm1_u_h{suffix}'][...,i]) for i in range(6))
        methods.extend(('M2',mode,'h',data[f'm2_u_h{suffix}'][...,i]) for i,mode in enumerate(('equal','R_sub')))
        methods.extend(('M3','joint',axis,data[f'm3_u_{axis}{suffix}']) for axis in ('h','v'))
        for method,mode,axis,estimate in methods:
            true_u=reference[axis]
            if estimate.ndim==3:
                true_u=true_u[...,None]
            errors={'direction_cosine':estimate-true_u,'projected_angle_deg':project(estimate)-project(true_u)}
            for name,record in scopes:
                for gate,ap_filter in mask_by_method[method].items():
                    eligible=record[:,None]&ap_filter
                    for a,ap in enumerate((*APS,'ALL')):
                        for target,error in errors.items():
                            chosen=error[eligible] if ap=='ALL' else error[:,a][eligible[:,a]]
                            metric=scores(chosen)
                            if target=='direction_cosine':
                                for threshold in ('lt5','lt10','lt15','lt20'):
                                    metric[threshold]=None
                            projection_rows.append(dict(scope=name,method=method,variant=mode,axis=axis,frequency_model=model,
                                                        quality=gate,ap=ap,target=target,**metric))
        prediction=data['m3_front_xyz' if model=='subcarrier' else 'm3_front_center_xyz']
        variants=[('M3_front_prior',prediction)]
        if model=='subcarrier':
            variants.extend([('M3_back_branch_diagnostic',data['m3_back_xyz']),('M3_zero_vertical_ablation',front_zero)])
        for variant,value in variants:
            errors=direction_errors(value,direction_truth)
            for name,record in scopes:
                for gate,ap_filter in mask_by_method['M3'].items():
                    eligible=record[:,None]&ap_filter
                    for a,ap in enumerate((*APS,'ALL')):
                        for target,error in errors.items():
                            selected=error[eligible] if ap=='ALL' else error[:,a][eligible[:,a]]
                            global_rows.append(dict(scope=name,method=variant,frequency_model=model,quality=gate,
                                                    ap=ap,target=target,**scores(selected)))
    return projection_rows,global_rows


def frequency_deltas(data):
    rows=[]
    pairs=[('M1','all_pairs','h',data['m1_u_h'],data['m1_u_h_center'])]
    pairs.extend(('M2',v,'h',data['m2_u_h'][...,i],data['m2_u_h_center'][...,i]) for i,v in enumerate(('equal','R_sub')))
    pairs.extend(('M3','joint',axis,data[f'm3_u_{axis}'],data[f'm3_u_{axis}_center']) for axis in ('h','v'))
    for method,variant,axis,exact,center in pairs:
        diff=project(exact)-project(center)
        flipped=(np.sign(exact)!=np.sign(center))&(np.abs(exact)>0.9)&(np.abs(center)>0.9)
        for a,ap in enumerate((*APS,'ALL')):
            x,y,z=(x if ap=='ALL' else x[:,a] for x in (diff,exact-center,flipped))
            rows.append(dict(method=method,variant=variant,axis=axis,ap=ap,theta_deg_mae=float(np.abs(x).mean()),
                             theta_deg_p95=float(np.percentile(np.abs(x),95)),theta_deg_max=float(np.max(np.abs(x))),
                             cosine_mae=float(np.abs(y).mean()),opposite_near_endfire=int(z.sum()),n=x.size))
    return rows


def quality_summary(data,reference,scopes,base):
    rows,bins=[],[]
    r_edges=[0,.4,.6,.7,.8,.9,.95,1.00001]
    snr_edges=[-np.inf,0,5,10,15,20,25,np.inf]
    for axis in ('h','v'):
        error=project(data[f'm3_u_{axis}'])-project(reference[axis])
        for feature in (f'{axis}_mean_r_sub',f'{axis}_r_pair',f'{axis}_snr'):
            quality=data[feature]
            for name,record in scopes:
                for gate,mask in [('all',record[:,None]&np.ones_like(base)),('S3_horizontal',record[:,None]&base)]:
                    for a,ap in enumerate((*APS,'ALL')):
                        values=quality[mask] if ap=='ALL' else quality[:,a][mask[:,a]]
                        quart=np.percentile(values,[25,50,75]) if values.size else [None]*3
                        rows.append(dict(scope=name,quality=gate,ap=ap,axis=axis,feature=feature,n=len(values),
                                         p25=quart[0],median=quart[1],p75=quart[2]))
            for lower,upper in zip((ed:=snr_edges if feature.endswith('snr') else r_edges)[:-1],ed[1:]):
                mask=(quality>=lower)&(quality<upper)
                bins.append(dict(axis=axis,feature=feature,lower=lower,upper=upper,**scores(error[mask])))
    return rows,bins


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cfg=read_json(args.config)
    with np.load(args.out/'aoa_estimates.npz',allow_pickle=False) as packed:
        data={key:packed[key] for key in packed.files}
    with np.load(cfg['s3_observations'],allow_pickle=False) as gt:
        for key in ('file_number','raw_index','timestamp_s','stride5_s3_split'):
            np.testing.assert_array_equal(data[key],gt[key])
        reference=dict(zip(('h','v'),[gt['ue_direction_local_right_front_up'][...,i] for i in (0,2)]))
        truth=gt['ue_direction_xyz']
        positions=gt['ue_xyz_m']
    geom=Path(cfg['s1_dir'])/'run01'
    _,_,dual,normal=array_inputs(read_json(geom/'geometry.json'),geom/'adjacent_pairs.csv')
    assert np.all(np.sum(truth*normal,axis=-1)>0)
    data['h_mean_r_sub']=data['h_r_sub'].mean(axis=-1)
    data['v_mean_r_sub']=data['v_r_sub'].mean(axis=-1)
    base=gate_mask(data,cfg['s3_gate'])
    split=data['stride5_s3_split']
    assert int(base[split==2].sum())==3954
    original=np.ones_like(base)
    error3d=direction_errors(data['m3_front_xyz'],truth)['direction_3d_deg']
    vertical_grid,chosen,selected=select_vertical_gate(cfg,data,base,split,error3d)
    gated=base&gate_mask(data,chosen)
    masks={m:{'all':original,'S3_horizontal':base} for m in ('M1','M2','M3')}
    masks['M3']['validated_HV']=gated
    scopes=[('ALL',np.ones_like(split,dtype=bool)),('train',split==0),('validation',split==1),('test',split==2),
            *((f'cf{file:02d}',data['file_number']==file) for file in (2,3,4))]
    _,_,front_zero,_,_=direction(data['m2_u_h'][...,1],np.zeros_like(data['m3_u_v']),dual,normal)
    projection,global_metrics=score_rows(data,reference,masks,scopes,front_zero,truth)
    quality,quality_bins=quality_summary(data,reference,scopes,base)
    coverage=[dict(scope=label,quality=qual,**ap_coverage(passed[mask])) for label,mask in scopes
              for qual,passed in [('all',original),('S3_horizontal',base),('validated_HV',gated)]]
    outputs={'projection_metrics':projection,'global_direction_metrics':global_metrics,'frequency_model_delta':frequency_deltas(data),
             'validation_threshold_scan':vertical_grid,'ap_coverage':coverage,'axis_quality_summary':quality,'axis_quality_bins':quality_bins}
    for name,rows in outputs.items():
        save_csv(args.out/f'{name}.csv',rows)
    np.savez_compressed(args.out/'evaluation_reference_and_masks.npz',ue_xyz_m=positions,truth_u_h=reference['h'],truth_u_v=reference['v'],
                        truth_direction_xyz=truth,s3_horizontal=base,validated_hv=gated,stride5_s3_split=split,
                        file_number=data['file_number'],raw_index=data['raw_index'],timestamp_s=data['timestamp_s'])
    summary={'vertical_gate_tuned_only_on':'validation','vertical_gate_objective':'Minimum validation 3D angle P95 under retention constraint',
             'selected_vertical_thresholds':chosen,'validation_choice':selected,
             'test_quality':[row for row in coverage if row['scope']=='test'],
             'test_direction':[row for row in global_metrics if row['scope']=='test' and row['ap']=='ALL' and row['frequency_model']=='subcarrier']}
    (args.out/'evaluation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:summary[key] for key in ('selected_vertical_thresholds','validation_choice','test_quality')}),flush=True)


if __name__=='__main__':
    main()
