"""Report circular error, residual bias and quality/coverage tradeoffs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from geometry_s3 import APS, read_json, wrap


GROUPS=('E0','E1','E2')
METHODS=('M0','M1','M2')


def csv_output(path, rows):
    with path.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(error_rad):
    angle=np.rad2deg(np.asarray(error_rad).ravel())
    values=angle[np.isfinite(angle)]
    names=('mae_deg','rmse_deg','median_abs_deg','p95_abs_deg','lt10','lt20','lt30')
    if not len(values):
        return dict(n=0,**dict.fromkeys(names))
    absolute=np.abs(values)
    median,p95=np.percentile(absolute,[50,95])
    return dict(n=len(values), **dict(zip(names,[float(np.mean(absolute,dtype=np.float64)),
        float(np.sqrt(np.mean(values.astype(np.float64)**2))),float(median),float(p95),
        *[float(np.mean(absolute<t)) for t in (10,20,30)]])))


def bias_metrics(angle):
    values=np.asarray(angle).ravel()
    values=values[np.isfinite(values)]
    if len(values)==0:
        return None,None
    mean=np.exp(1j*values).mean(dtype=np.complex128)
    return float(np.rad2deg(np.angle(mean))),float(np.abs(mean))


def error_cuts(data, all_errors, scopes, cfg):
    pair_rows,location_rows,split_rows=[],[],[]
    edges=[np.inf if edge is None else edge for edge in cfg['distance_edges_m']]
    for tag, mask in scopes:
        for g,group in enumerate(GROUPS):
            for m,method in enumerate(METHODS):
                error=all_errors[m][mask,g]
                for a,ap in enumerate((*APS,'ALL')):
                    part=error if ap=='ALL' else error[:,a]
                    pair_rows.append(dict(file_id=tag,group=group,method=method,ap=ap,pair='ALL',**evaluate(part)))
                    if method=='M0' and ap!='ALL':
                        for p in range(6):
                            pair_rows.append(dict(file_id=tag,group=group,method=method,ap=ap,pair=f'P{p+1}',**evaluate(part[:,p])))
                ranges=data['range_m'][mask]
                for lo,hi in zip(edges[:-1],edges[1:]):
                    formed=(ranges>=lo)&(ranges<hi)
                    for a,ap in enumerate((*APS,'ALL')):
                        selected=error[formed] if ap=='ALL' else error[formed[:,a],a]
                        location_rows.append(dict(file_id=tag,group=group,method=method,ap=ap,range_lower_m=lo,
                                                  range_upper_m=hi, **evaluate(selected)))
    split=data['stride5_s3_split']
    original=data['stride5_original_split']
    selections=[('stride5',split>=0),('original_train',original==0),('train',split==0),
                ('validation',split==1),('test',split==2)]
    for tag,fmask in scopes:
        for name,smask in selections:
            records=fmask&smask
            for g,group in enumerate(GROUPS):
                for m,method in enumerate(METHODS):
                    error=all_errors[m][records,g]
                    for a,ap in enumerate((*APS,'ALL')):
                        part=error if ap=='ALL' else error[:,a]
                        split_rows.append(dict(file_id=tag,split=name,group=group,method=method,ap=ap,
                                               records=int(records.sum()),**evaluate(part)))
    return pair_rows,location_rows,split_rows


def far_field_diagnostics(data, scopes, cfg):
    rows=[]
    delta=wrap(data['theory_far_rad']-data['theory_exact_rad'])
    edges=[np.inf if v is None else v for v in cfg['distance_edges_m']]
    for tag,mask in scopes:
        for a,ap in enumerate((*APS,'ALL')):
            selected=delta[mask] if ap=='ALL' else delta[mask,a]
            ranges=data['range_m'][mask] if ap=='ALL' else data['range_m'][mask,a]
            for lo,hi in [(0,np.inf),*zip(edges[:-1],edges[1:])]:
                part=selected[(ranges>=lo)&(ranges<hi)]
                maximum=float(np.max(np.abs(np.rad2deg(part)))) if part.size else None
                rows.append(dict(file_id=tag,ap=ap,range_lower_m=lo,range_upper_m=hi,max_abs_deg=maximum,**evaluate(part)))
    return rows


def quality_variables(data, g, m):
    if m==0:
        pair=data['r_sub'][:,g]
        return [('R_sub',pair),('R_pair',np.broadcast_to(data['r_pair'][:,g,:,None],pair.shape)),('SNR',data['snr_pair'])]
    return [('R_sub',data['ap_mean_r_sub'][:,g,:,None]),('R_pair',data['r_pair'][:,g,:,None]),('SNR',data['snr_ap'][...,None])]


def quality_bins(data, all_errors, cfg):
    rows=[]
    rs=cfg['r_edges']
    ss=[(-np.inf if i==0 else np.inf) if value is None else value for i,value in enumerate(cfg['snr_edges'])]
    for g,group in enumerate(GROUPS):
        for m,method in enumerate(METHODS):
            error=all_errors[m][:,g]
            for label,quality in quality_variables(data,g,m):
                edges=ss if label=='SNR' else rs
                for b,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                    keep=(quality>=lo)&((quality<=hi) if b==len(edges)-2 else (quality<hi))
                    for a,ap in enumerate((*APS,'ALL')):
                        part=error[keep] if ap=='ALL' else error[:,a][keep[:,a]]
                        rows.append(dict(group=group,method=method,quality=label,ap=ap,lower=lo,upper=hi,**evaluate(part)))
    return rows


def quality_thresholds(data, all_errors, cfg):
    rows=[]
    split=data['stride5_s3_split']
    scopes=[('ALL',np.ones(len(split),dtype=bool)),('stride5',split>=0),('train',split==0),
            ('validation',split==1),('test',split==2)]
    policies=[('all',None,None,None)]
    policies.extend(('mean_R_sub',v,None,None) for v in cfg['r_thresholds'] if v>0)
    policies.extend(('R_pair',None,v,None) for v in cfg['r_thresholds'] if v>0)
    policies.extend(('AP_SNR',None,None,v) for v in cfg['snr_thresholds'])
    policies.extend(('joint',*limits) for limits in cfg['joint_thresholds'])
    policies.extend(('pair_R_sub',v,None,None) for v in cfg['r_thresholds'] if v>0)
    for name,mask in scopes:
        for g,group in enumerate(GROUPS):
            rsub=data['ap_mean_r_sub'][mask,g]
            rpair=data['r_pair'][mask,g]
            snr=data['snr_ap'][mask]
            for policy,sub_min,pair_min,snr_min in policies:
                if policy=='pair_R_sub':
                    pair_keep=data['r_sub'][mask,g]>=sub_min
                    ap_keep=pair_keep.any(axis=-1)
                    methods=(0,)
                else:
                    ap_keep=np.ones_like(rpair,dtype=bool)
                    for field,minimum in ((rsub,sub_min),(rpair,pair_min),(snr,snr_min)):
                        if minimum is not None:
                            ap_keep &= field>=minimum
                    methods=range(3)
                n_ap=np.bincount(ap_keep.sum(axis=1),minlength=5)
                assert n_ap.sum()==int(mask.sum())
                for m in methods:
                    error=all_errors[m][mask,g]
                    if m==0 and policy=='pair_R_sub':
                        chosen=error[pair_keep]
                    else:
                        chosen=error[ap_keep]
                    data_row=evaluate(chosen)
                    rows.append(dict(split=name,group=group,method=METHODS[m],policy=policy,r_sub_min=sub_min,
                        r_pair_min=pair_min,snr_min=snr_min,records=int(mask.sum()),
                        total_observations=int(np.isfinite(error).sum()),obs_coverage=data_row['n']/np.isfinite(error).sum(),
                        **{f'fraction_{i}_ap':float(n_ap[i]/n_ap.sum()) for i in range(5)},**data_row))
    return rows


def residual_diagnostics(data, cfg, scopes):
    rows,sector_rows,shift_rows=[],[],[]
    edges=cfg['azimuth_edges_deg']
    for file_id,mask in scopes:
        if file_id!='ALL':
            cal=read_json(Path(cfg['raw_dir'])/f'reftx-offsets-dichasus-{file_id}.json')
            cpo,sto=np.array(cal['cpo']),np.array(cal['sto'])
            cpo_delta=cpo[data['right_channel']]-cpo[data['left_channel']]
            sto_delta=sto[data['right_channel']]-sto[data['left_channel']]
            center_shift=wrap(cpo_delta+np.pi*sto_delta)
            observed_shift=wrap(data['phase_rad'][mask,2]-data['phase_rad'][mask,0])
        for a,ap in enumerate(APS):
            for p in range(6):
                left,right=(int(data[key][a,p]) for key in ('left_channel','right_channel'))
                for g,group in enumerate(GROUPS):
                    error=data['error_rad'][mask,g,a,p]
                    bias,concentration=bias_metrics(error)
                    flag=len(error)>=100 and abs(bias)>=10 and concentration>=0.6
                    rows.append(dict(file_id=file_id,group=group,ap=ap,pair=f'P{p+1}',left_channel=left,right_channel=right,
                        n=len(error),circular_bias_deg=bias,residual_concentration=concentration,
                        candidate_fixed_bias=flag,official_center_shift_deg=float(np.rad2deg(center_shift[a,p])) if file_id!='ALL' else None))
                if file_id=='ALL':
                    continue
                delta_error=wrap(observed_shift[:,a,p]-center_shift[a,p])
                shift_rows.append(dict(file_id=file_id,ap=ap,pair=f'P{p+1}',left_channel=left,right_channel=right,
                    cpo_delta_rad=cpo_delta[a,p],sto_delta_samples=sto_delta[a,p],
                    official_center_shift_deg=float(np.rad2deg(center_shift[a,p])),
                    mean_observed_shift_deg=bias_metrics(observed_shift[:,a,p])[0],
                    mae_deviation_from_official_center_shift_deg=evaluate(delta_error)['mae_deg']))
                for lo,hi in zip(edges[:-1],edges[1:]):
                    az=data['local_azimuth_deg'][mask,a]
                    selected=(az>=lo)&(az<hi)
                    values=data['error_rad'][mask,2,a,p][selected]
                    bias,concentration=bias_metrics(values)
                    sector_rows.append(dict(file_id=file_id,ap=ap,pair=f'P{p+1}',azimuth_lower_deg=lo,azimuth_upper_deg=hi,
                        n=len(values),circular_bias_deg=bias,residual_concentration=concentration,mae_deg=evaluate(values)['mae_deg']))
    return rows,sector_rows,shift_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cfg=read_json(args.config)
    needed=('file_number','error_rad','fused_error_rad','range_m','theory_far_rad','theory_exact_rad','local_azimuth_deg',
            'r_sub','r_pair','ap_mean_r_sub','snr_ap','snr_pair','stride5_s3_split','stride5_original_split',
            'left_channel','right_channel','phase_rad')
    with np.load(args.out/'s3_observations.npz',allow_pickle=False) as packed:
        data={key:packed[key] for key in needed}
    errors=(data['error_rad'],data['fused_error_rad'][:,:,0,:,None],data['fused_error_rad'][:,:,1,:,None])
    num=data['file_number']
    scopes=[('ALL',np.ones_like(num,dtype=bool)),*((f'cf{k:02d}',num==k) for k in (2,3,4))]
    outputs={}
    outputs['error_metrics'],outputs['distance_metrics'],outputs['stride5_split_metrics']=error_cuts(data,errors,scopes,cfg)
    outputs['far_field_vs_exact']=far_field_diagnostics(data,scopes,cfg)
    outputs['quality_bins']=quality_bins(data,errors,cfg)
    outputs['quality_thresholds']=quality_thresholds(data,errors,cfg)
    outputs['circular_bias'],outputs['bias_by_azimuth'],outputs['calibration_relation']=residual_diagnostics(data,cfg,scopes)
    outputs['sign_check']=[dict(group=group,convention=label,**evaluate(wrap(data['phase_rad'][:,g]-sign*data['theory_exact_rad'])))
                           for g,group in enumerate(GROUPS) for sign,label in [(1,'physical_positive'),(-1,'flipped_diagnostic')]]
    for name,rows in outputs.items():
        csv_output(args.out/f'{name}.csv',rows)
    for row in outputs['error_metrics']:
        if (row['file_id'],row['ap'],row['pair'])==('ALL','ALL','ALL'):
            print(row,flush=True)


if __name__=='__main__':
    main()
