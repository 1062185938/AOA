"""Compute exact and far-field pair phases on the S2 frequency grid."""

import argparse
import csv
import glob
import hashlib
import json
from pathlib import Path

import numpy as np


C = 299_792_458.0
APS = 'ABCD'
KEYS = ('file_number','raw_index','timestamp_s','ue_xyz_m','stride5_index')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def unit_rows(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def horizontal_endpoints(spec_aps):
    locations = np.array([ap['element_xyz_m'] for ap in spec_aps])
    channels = np.array([ap['channels'] for ap in spec_aps])
    left_xyz = locations[:, :, :-1].reshape(4,6,3)
    right_xyz = locations[:, :, 1:].reshape(4,6,3)
    left_ch = channels[:, :, :-1].reshape(4,6)
    right_ch = channels[:, :, 1:].reshape(4,6)
    return left_xyz,right_xyz,left_ch,right_ch


def verify_geometry(aps, left_xyz, right_xyz, left_ch, right_ch, pairs_path):
    with Path(pairs_path).open(encoding='utf-8',newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['axis']=='horizontal']
    assert len(rows)==24
    for a,ap in enumerate(aps):
        subset=[row for row in rows if row['ap']==APS[a]]
        expected=[(i//3,i%3,i//3,i%3+1) for i in range(6)]
        assert [(int(x['from_row']),int(x['from_col']),int(x['to_row']),int(x['to_col'])) for x in subset]==expected
        np.testing.assert_array_equal(left_ch[a],[int(x['from_channel']) for x in subset])
        np.testing.assert_array_equal(right_ch[a],[int(x['to_channel']) for x in subset])
        np.testing.assert_allclose(right_xyz[a]-left_xyz[a],
                                   [[float(x[k]) for k in ('dx_m','dy_m','dz_m')] for x in subset], atol=1e-12)
    right = unit_rows([ap['right'] for ap in aps])
    front = unit_rows([ap['front'] for ap in aps])
    up = unit_rows([ap['up'] for ap in aps])
    assert np.all(np.sum(np.cross(up,front)*right,axis=1)>0.999)
    np.testing.assert_allclose(right_xyz-left_xyz, np.broadcast_to(
        np.asarray([ap['spacing_m'][0] for ap in aps])[:,None,None]*right[:,None,:],(4,6,3)),atol=1e-12)
    # A synthetic source shifted toward the right endpoint produces positive phase.
    endpoints = np.array([[-0.059,0,0],[0.059,0,0]])
    distance = np.linalg.norm(np.array([2.,10.,0.])-endpoints,axis=1)
    phase = 2*np.pi*1.272e9/C*(distance[0]-distance[1])
    field = np.exp(-1j*2*np.pi*1.272e9/C*distance)
    assert 0<phase<np.pi
    np.testing.assert_allclose(np.angle(field[1]*np.conj(field[0])),phase,atol=1e-12)
    return right,front,up


def model_phases(diff_m, frequencies_hz, chunk):
    out = np.empty(diff_m.shape,dtype=np.float32)
    wavenumber = 2*np.pi*frequencies_hz/C
    for start in range(0,len(diff_m),chunk):
        section = slice(start,start+chunk)
        mean = np.exp(1j*diff_m[section,...,None]*wavenumber).mean(axis=-1)
        assert np.abs(mean).min()>0.99
        out[section]=np.angle(mean)
    return out


def split_stride5(cfg, old):
    (b1,) = glob.glob(cfg['b1_test_chart'])
    (p2,) = glob.glob(cfg['p2_test_chart'])
    with np.load(b1,allow_pickle=False) as base, np.load(p2,allow_pickle=False) as proposed:
        test=np.asarray(proposed['sample_indices'])
        np.testing.assert_array_equal(test,base['sample_indices'])
    ids=old['stride5_index']
    assert np.array_equal(np.sort(ids[ids>=0]),np.arange(16681)) and len(test)==3336
    original=np.full(ids.size,-1,dtype=np.int8)
    original[ids>=0]=0
    original[np.isin(ids,test)]=2
    split=original.copy()
    for number in (2,3,4):
        candidates=np.flatnonzero((original==0)&(old['file_number']==number))
        order=candidates[np.argsort(old['timestamp_s'][candidates], kind='stable')]
        count=round(len(order)*cfg['validation_fraction_of_original_train_per_file'])
        if count:
            split[order[-count:]]=1
    assert np.array_equal(np.flatnonzero(split==2),np.flatnonzero(original==2))
    return original,split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cfg=read_json(args.config)
    geometry=read_json(cfg['geometry_path'])
    aps=geometry['aps']
    left,right,left_ch,right_ch=horizontal_endpoints(aps)
    right_axis,front_axis,up_axis=verify_geometry(aps,left,right,left_ch,right_ch,cfg['pairs_path'])
    with np.load(cfg['s2_phase_path'],allow_pickle=False) as s2, np.load(cfg['s1_records_path'],allow_pickle=False) as s1:
        old={key:s2[key] for key in KEYS}
        for key in KEYS:
            np.testing.assert_array_equal(s1[key],old[key])
        snr=s1['snr']
        measured,r_sub=s2['phase_rad'],s2['coherence_r']
        support,signed_bins=s2['valid_bins_count'],s2['signed_frequency_bins']
    N=len(old['raw_index'])
    assert measured.shape==r_sub.shape==(N,3,4,6) and support.shape==(N,4,6)
    np.testing.assert_array_equal(signed_bins,np.r_[np.arange(-64,0),np.arange(1,65)])
    assert np.all(support==len(signed_bins)) and np.isfinite(measured).all() and np.isfinite(r_sub).all()
    assert snr.shape==(N,4,2,4) and np.isfinite(snr).all()
    frequencies=geometry['carrier_hz']+signed_bins*geometry['bandwidth_hz']/1024
    center=np.array([ap['center_m'] for ap in aps])
    ue=old['ue_xyz_m']
    delta=ue[:,None,:]-center
    range_m=np.linalg.norm(delta,axis=-1)
    direction=delta/range_m[...,None]
    local=np.stack([np.sum(direction*axis,axis=-1) for axis in (right_axis,front_axis,up_axis)],axis=-1)
    azimuth=np.rad2deg(np.arctan2(local[...,0],local[...,1]))
    elevation=np.rad2deg(np.arctan2(local[...,2],np.hypot(local[...,0],local[...,1])))
    path_left=np.linalg.norm(ue[:,None,None,:]-left,axis=-1)
    path_right=np.linalg.norm(ue[:,None,None,:]-right,axis=-1)
    exact=model_phases(path_left-path_right,frequencies,cfg['theory_chunk'])
    far=model_phases(np.einsum('nad,apd->nap',direction,right-left),frequencies,cfg['theory_chunk'])
    error=wrap(measured-exact[:,None]).astype(np.float32)
    phasors=np.exp(1j*measured)
    theor_phasors=np.exp(1j*exact)[:,None]
    circular_ap=phasors.mean(axis=-1)
    weighted_ap=(r_sub*phasors).sum(axis=-1)
    assert np.all(np.abs(circular_ap)>1e-12) and np.all(np.abs(weighted_ap)>1e-12)
    r_pair=np.clip(np.abs(circular_ap),0,1)
    m1=np.angle(circular_ap)
    m2=np.angle(weighted_ap)
    m1_theory=np.broadcast_to(np.angle(theor_phasors.mean(axis=-1)),m1.shape)
    m2_theory=np.angle((r_sub*theor_phasors).sum(axis=-1))
    fused=np.stack((m1,m2),axis=2).astype(np.float32)
    fused_theory=np.stack((m1_theory,m2_theory),axis=2).astype(np.float32)
    fused_error=wrap(fused-fused_theory).astype(np.float32)
    assert np.isfinite(fused_error).all()
    snr_pair=np.minimum(snr[:,:,:,:-1],snr[:,:,:,1:]).reshape(N,4,6)
    snr_ap=np.median(snr,axis=(2,3))
    original,split=split_stride5(cfg,old)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'s3_observations.npz',**old,phase_rad=measured,
        theory_exact_rad=exact,theory_far_rad=far,error_rad=error,r_sub=r_sub,r_pair=r_pair,
        snr_pair=snr_pair,snr_ap=snr_ap,range_m=range_m,ue_direction_xyz=direction,
        ue_direction_local_right_front_up=local,local_azimuth_deg=azimuth,local_elevation_deg=elevation,
        fused_phase_rad=fused,fused_theory_rad=fused_theory,fused_error_rad=fused_error,
        ap_mean_r_sub=r_sub.mean(axis=-1),stride5_original_split=original,stride5_s3_split=split,
        signed_frequency_bins=signed_bins,frequency_hz=frequencies,valid_bins_count=support,
        left_channel=left_ch,right_channel=right_ch)
    report={'records':N,'groups':['E0','E1','E2'],'fused_methods':['M1','M2'],'pair_shape':list(measured.shape),
            'records_behind_ap':[int(x) for x in (local[...,1]<=0).sum(axis=0)],
            'range_min_max_m':[float(range_m.min()),float(range_m.max())],
            'split_counts':{label:int((split==i).sum()) for label,i in [('train',0),('validation',1),('test',2),('outside_stride5',-1)]},
            'split_by_file':{str(num):[int(((old['file_number']==num)&(split==i)).sum()) for i in (0,1,2)] for num in (2,3,4)},
            'geometry_sha256':hashlib.sha256(Path(cfg['geometry_path']).read_bytes()).hexdigest(),
            'numpy':np.__version__}
    (args.out/'model_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
