"""Summarize coverage and conditional grid errors without replacing invalid records."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def csv_rows(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    return float(np.median(values)) if len(values) else None


def errors(x,record):
    valid=record&np.isfinite(x)
    y=x[valid].astype(np.float64)
    n=len(y)
    return dict(records=int(record.sum()),valid=n,coverage=float(n/record.sum()) if record.any() else None,
                mae_m=float(y.mean()) if n else None,median_m=median(y),
                rmse_m=float(np.sqrt(np.mean(y*y))) if n else None,p95_m=float(np.percentile(y,95)) if n else None,
                **{key:float(np.mean(y<t)) if n else None for key,t in [('lt_0p5m',.5),('lt_1m',1),('lt_2m',2)]})


def summarize(result,k,record):
    e=errors(result['position_error_m'][k],record)
    chosen=record&np.isfinite(result['position_error_m'][k])
    counts=result['active_ap_count'][k]
    def avg(key):
        return float(result[key][k,chosen].mean()) if chosen.any() else None
    wins_mirror=None if not chosen.any() else float((result['truth_loss'][k,chosen]+1e-7<result['mirror_x_loss'][k,chosen]).mean())
    wins_rotation=None if not chosen.any() else float((result['truth_loss'][k,chosen]+1e-7<result['rotate_180_loss'][k,chosen]).mean())
    return dict(**e,truth_loss_median=median(result['truth_loss'][k,chosen]),min_loss_median=median(result['minimum_loss'][k,chosen]),
                truth_rank_pct_median=median(result['truth_percentile'][k,chosen]),truth_rank_pct_mean=avg('truth_percentile'),
                low_area_m2_median=median(result['low_area_m2'][k,chosen]),low_area_m2_p95=float(np.percentile(result['low_area_m2'][k,chosen],95)) if chosen.any() else None,
                low_within_0p25m=avg('low_near_truth'),low_beyond_2m=avg('low_far_from_minimum'),
                sigma_min_median=median(result['sigma_min'][k,chosen]),condition_median=median(result['condition'][k,chosen]),
                weak_rank2_fraction=float((result['sigma_min'][k,chosen]<0.02).mean()) if chosen.any() else None,
                rear_active_fraction=float((result['rear_active_count'][k,chosen]>0).mean()) if chosen.any() else None,
                truth_wins_mirror_x=wins_mirror,truth_wins_rotate180=wins_rotation,
                **{f'count_{i}_ap':int(((counts==i)&record).sum()) for i in range(5)})


def axis_labels(obs):
    h,v=obs['h_pass'].any(axis=1),obs['v_pass'].any(axis=1)
    return [('none',~h&~v),('only_horizontal',h&~v),('only_vertical',~h&v),('both',h&v),
            ('both_same_ap',(obs['h_pass']&obs['v_pass']).any(axis=1))]


def group_slices(result,obs,xyz,centers):
    axes=axis_labels(obs)
    ranges=np.linalg.norm(xyz[:,None,:]-centers,axis=-1)
    split=obs['stride5_s3_split']
    rows=[]
    for j,group in enumerate(result['groups']):
        h,v=result['weight_h'][j],result['weight_v'][j]
        count=(h|v).sum(axis=-1)
        distances=np.min(np.where(h|v,ranges,np.inf),axis=-1)
        indexes=[('active_ap',str(n),count==n) for n in range(5)]
        indexes.extend(('qualified_axis',name,mask) for name,mask in axes)
        for lo,hi in ((0,3),(3,5),(5,8),(8,11),(11,14),(14,np.inf)):
            indexes.append(('nearest_active_ap_range_m',f'[{lo},{hi})',(distances>=lo)&(distances<hi)))
        for key,a,b,edges in [('R_pair',obs['h_r_pair'],obs['v_r_pair'],(0,.6,.8,.9,1.0001)),
                              ('mean_R_sub',obs['h_quality'],obs['v_quality'],(0,.7,.85,.9,.95,1.0001)),
                              ('SNR',obs['ap_snr'],obs['v_snr'],(-np.inf,5,10,15,20,25,np.inf))]:
            mean=((h*a+v*b).sum(axis=1))/np.maximum((h.sum(axis=1)+v.sum(axis=1)),1)
            indexes.extend((f'active_mean_{key}',f'[{lo},{hi})',(mean>=lo)&(mean<hi)&(count>0)) for lo,hi in zip(edges[:-1],edges[1:]))
        for label,flag in [('endfire_sign_flip',(h&obs['endfire_h']|v&obs['endfire_v']).any(axis=1)),
                            ('S4_disk_projection',((h|v)&obs['m3_disk_projected']).any(axis=1))]:
            indexes.extend([('ambiguity',label,flag&(count>0)),('ambiguity',f'without_{label}',~flag&(count>0))])
        for scope,scope_mask in [('ALL',np.ones(len(split),bool)),('test',split==2)]:
            for kind,tag,m in indexes:
                rows.append(dict(scope=scope,group=group,stratum=kind,bin=tag,**summarize(result,j,m&scope_mask)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    spec=json.loads(args.config.with_name('geometry_s1_snapshot.json').read_text())
    centers=np.array([a['center_m'] for a in spec['aps']])
    obs=read_npz(args.out/'observations.npz')
    truth=read_npz(args.out/'truth_eval.npz')['ue_xyz_m']
    result=read_npz(args.out/'per_record_grid.npz')
    heights=read_npz(args.out/'height_sensitivity.npz')
    split=obs['stride5_s3_split']
    N=len(split)
    scopes=[('ALL',np.ones(N,bool)),('original_train',split!=2),('train',split==0),('validation',split==1),('test',split==2)]
    scopes.extend((f'cf{f:02}',obs['file_number']==f) for f in (2,3,4))
    group_table=[]
    for scope,record in scopes:
        for j,group in enumerate(result['groups']):
            group_table.append(dict(scope=scope,group=group,**summarize(result,j,record)))
    csv_rows(args.out/'group_summary.csv',group_table)
    csv_rows(args.out/'subgroup_summary.csv',group_slices(result,obs,truth,centers))
    by_name={group:i for i,group in enumerate(result['groups'])}
    compare=[('all_real_groups',('G1','G2','G3','G4','G5','G6'))]
    compare.extend((f'{a}_vs_{b}',(a,b)) for a,b in itertools.combinations(('G1','G2','G3','G4','G5','G6'),2))
    compare.extend([('phase_far_vs_exact_h',('G5','G5_exact')),('phase_far_vs_exact_hv',('G6','G6_exact'))])
    axes=dict(axis_labels(obs))
    h_count=obs['h_pass'].sum(axis=1)
    match_rows=[]
    for scope,mask in scopes[:5]:
        for name,groups in compare:
            indexes=[by_name[group] for group in groups]
            keep=np.isfinite(result['position_error_m'][indexes]).all(axis=0)
            for label,qual in [('any',np.ones(N,bool)),('both',axes['both']),
                               ('one_screened_horizontal_ap',h_count==1),('at_least_two_screened_horizontal_ap',h_count>=2),
                               ('endfire_H', (obs['endfire_h'] & obs['h_pass']).any(axis=1)),
                               ('endfire_H_any_ap',obs['endfire_h'].any(axis=1))]:
                used=mask&keep&qual
                for group,j in zip(groups,indexes):
                    match_rows.append(dict(scope=scope,comparison=name,subset=label,group=group,
                                           matched_fraction=float(used.sum()/mask.sum()),**summarize(result,j,used)))
    csv_rows(args.out/'matched_comparisons.csv',match_rows)
    height_rows=[]
    for i,height in enumerate(heights['height_m']):
        for j,group in enumerate(heights['groups']):
            for scope,subset in scopes:
                height_rows.append(dict(scope=scope,height_m=height,group=group,**errors(heights['position_error_m'][i,j],subset)))
    csv_rows(args.out/'height_summary.csv',height_rows)
    height_subsets=[('test_only_horizontal',(split==2)&axes['only_horizontal']),
                    ('test_only_vertical',(split==2)&axes['only_vertical']),('test_both_axes',(split==2)&axes['both'])]
    height_axis_rows=[]
    for i,height in enumerate(heights['height_m']):
        for j,group in enumerate(heights['groups']):
            for scope,subset in height_subsets:
                height_axis_rows.append(dict(scope=scope,height_m=height,group=group,**errors(heights['position_error_m'][i,j],subset)))
    csv_rows(args.out/'height_axis_summary.csv',height_axis_rows)
    for row in group_table:
        if row['scope']=='test':
            print(json.dumps(row),flush=True)


if __name__=='__main__':
    main()
