"""Estimate horizontal/vertical direction cosines from calibrated CSI, with no UE input."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


C = 299_792_458.


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dot_rows(frames, bases):
    return np.einsum('bac,acd->bad', frames, bases)


def normalized(vectors):
    values=np.asarray(vectors,dtype=np.float64)
    return values/np.linalg.norm(values,axis=-1,keepdims=True)


def array_inputs(geometry, pairs_path):
    aps=geometry['aps']
    mapping=np.array([a['channels'] for a in aps])
    physical=np.array([a['element_xyz_m'] for a in aps])
    h=physical[:,:,1:]-physical[:,:,:-1]
    v=physical[:,0]-physical[:,1]
    right=normalized([a['right'] for a in aps])
    up=normalized([a['up'] for a in aps])
    front=normalized(np.cross(right,up))
    normal_check=np.sum(front*normalized([a['front'] for a in aps]),axis=-1)
    assert np.all(normal_check>0.9999)
    spacing=np.stack([np.linalg.norm(h[:,0,0],axis=-1),np.linalg.norm(v[:,0],axis=-1)],axis=-1)
    np.testing.assert_allclose(h,np.broadcast_to(right[:,None,None,:]*spacing[:,0,None,None,None],h.shape),atol=1e-10)
    np.testing.assert_allclose(v,np.broadcast_to(up[:,None,:]*spacing[:,1,None,None],v.shape),atol=1e-10)
    with Path(pairs_path).open(encoding='utf-8',newline='') as file:
        pairs=list(csv.DictReader(file))
    for i,ap in enumerate('ABCD'):
        h_pairs=[(int(a),int(b)) for a,b in zip(mapping[i,:,:-1].ravel(),mapping[i,:,1:].ravel())]
        v_pairs=[(int(a),int(b)) for a,b in zip(mapping[i,1],mapping[i,0])]
        for axis,expected in [('horizontal',h_pairs),('vertical',v_pairs)]:
            recorded=[(int(r['from_channel']),int(r['to_channel'])) for r in pairs if r['axis']==axis and r['ap']==ap]
            assert expected==recorded
    axes=np.stack([right,up],axis=1)
    dual=np.linalg.solve(axes@axes.transpose(0,2,1),axes)
    return mapping,spacing,dual,front


def iterate_fit(z, wavenumbers, seed):
    u=seed.copy()
    for _ in range(2):
        polar=z*np.exp((-1j*(u[...,None]*wavenumbers)).astype(np.complex64))
        slope=np.sum(polar.imag*wavenumbers,axis=-1)
        curvature=np.sum(polar.real*wavenumbers**2,axis=-1)
        positive_curvature=curvature>1e-6
        step=np.divide(slope,curvature,out=np.zeros_like(slope),where=positive_curvature)
        u=np.clip(u+np.clip(step,-0.15,0.15),-1,1)
    score=np.real(np.sum(z*np.exp((-1j*(u[...,None]*wavenumbers)).astype(np.complex64)),axis=-1))
    return u,score


def estimate_cosine(z, kd, kd_center):
    """Circular fit with actual kd(k), including the opposite near-endfire branch."""
    center=np.clip(np.angle(z.mean(axis=-1))/kd_center,-1,1)
    kd=np.broadcast_to(kd,z.shape)
    cosine,score=iterate_fit(z,kd,center)
    boundary=np.abs(center)>=0.9
    if boundary.any():
        alternate,alt_score=iterate_fit(z[boundary],kd[boundary],-np.sign(center[boundary]))
        better=alt_score>score[boundary]
        cosine[boundary]=np.where(better,alternate,cosine[boundary])
    return cosine,center


def phasor(z):
    mag=np.abs(z)
    assert np.all(np.isfinite(mag)&(mag>0))
    return z/mag


def coherence(unit):
    average=unit.mean(axis=-1)
    r_sub=np.abs(average)
    assert np.all(r_sub>1e-8)
    r_pair=np.abs((average/r_sub).mean(axis=-1))
    return r_sub,r_pair


def direction(h, v, dual, normal):
    tangent=dot_rows(np.stack([h,v],axis=-1),dual)
    norm=np.linalg.norm(tangent,axis=-1)
    scale=np.maximum(1,norm)
    tangent=tangent/scale[...,None]
    normal_part=np.sqrt(np.maximum(0,1-np.sum(tangent**2,axis=-1)))
    front=tangent+normal_part[...,None]*normal
    back=tangent-normal_part[...,None]*normal
    return h/scale,v/scale,front,back,norm>1


def verify_synthetic(kd,kd_center):
    target=np.array([-.9998,-.57,0,.34,.9998],dtype=np.float32)
    field=np.exp(1j*target[:,None]*kd[0,0])
    estimate,_=estimate_cosine(field,kd[0,0],kd_center[0,0])
    np.testing.assert_allclose(estimate,target,atol=5e-5)


def process(batch, multiplier, shifted, kd_h, kd_v, kc_h, kc_v, dual, normal):
    z=batch['csi'][...,shifted]*multiplier
    h=phasor((z[:,:, :,1:]*z[:,:,:,:-1].conj()).reshape(-1,4,6,len(shifted)))
    v=phasor(z[:,:,0]*z[:,:,1].conj())
    r_h,rp_h=coherence(h)
    r_v,rp_v=coherence(v)
    m1,m1_center=estimate_cosine(h,kd_h,kc_h)
    h_equal=h.mean(axis=2,keepdims=True)
    h_weighted=(h*r_h[...,None]).sum(axis=2,keepdims=True)/r_h.sum(axis=2,keepdims=True)[...,None]
    v_weighted=(v*r_v[...,None]).sum(axis=2,keepdims=True)/r_v.sum(axis=2,keepdims=True)[...,None]
    m2,m2_center=estimate_cosine(np.concatenate((h_equal,h_weighted),axis=2),kd_h,kc_h)
    north,north_center=estimate_cosine(v_weighted,kd_v,kc_v)
    m3h,m3v,front,back,projected=direction(m2[...,1],north[...,0],dual,normal)
    c_h,c_v,c_front,_,_=direction(m2_center[...,1],north_center[...,0],dual,normal)
    snr=batch['snr']
    hs=np.minimum(snr[:,:,:,1:],snr[:,:,:,:-1]).reshape(-1,4,6)
    vs=np.minimum(snr[:,:,0],snr[:,:,1])
    return {'m1_u_h':m1,'m1_u_h_center':m1_center,'m2_u_h':m2,'m2_u_h_center':m2_center,
            'm3_u_h':m3h,'m3_u_v':m3v,'m3_v_before_projection':north[...,0],
            'm3_u_h_center':c_h,'m3_u_v_center':c_v,'m3_front_center_xyz':c_front,
            'm3_front_xyz':front,'m3_back_xyz':back,'m3_disk_projected':projected,
            'h_r_sub':r_h,'h_r_pair':rp_h,'v_r_sub':r_v,'v_r_pair':rp_v,
            'h_snr_pair':hs,'v_snr_pair':vs,'h_snr':np.median(hs,axis=-1),
            'v_snr':np.median(vs,axis=-1),'ap_snr':np.median(snr,axis=(2,3))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cfg=read_json(args.config)
    s1=Path(cfg['s1_dir']).resolve()
    sys.path.insert(0,str(s1))
    from read_s1 import iter_batches

    geometry=read_json(s1/'run01/geometry.json')
    mapping,spacing,dual,normal=array_inputs(geometry,s1/'run01/adjacent_pairs.csv')
    keys=('file_number','raw_index','timestamp_s','stride5_index','stride5_s3_split')
    # Do not load any true position or geometric direction arrays before estimating.
    with np.load(cfg['s3_observations'],allow_pickle=False) as previous:
        index={key:previous[key] for key in keys}
        h_prior=previous['r_sub'][:,2]
        rp_prior=previous['r_pair'][:,2]
        signed=previous['signed_frequency_bins']
        frequency=previous['frequency_hz']
    np.testing.assert_array_equal(signed,np.r_[np.arange(-64,0),np.arange(1,65)])
    np.testing.assert_allclose(frequency,geometry['carrier_hz']+signed*geometry['bandwidth_hz']/1024,rtol=0,atol=1e-6)
    kc=(2*np.pi*geometry['carrier_hz']/C*spacing).astype(np.float32)
    kd=(2*np.pi/C*spacing[:,:,None]*frequency).astype(np.float32)
    kd_h,kd_v,kc_h,kc_v=kd[:,0,None,:],kd[:,1,None,:],kc[:,0,None],kc[:,1,None]
    verify_synthetic(kd_h,kc_h)
    root=Path(cfg['raw_dir'])
    shifted=signed+512
    args.out.mkdir(parents=True,exist_ok=False)
    storage={}
    sizes={}
    total=len(index['raw_index'])
    for file_id in cfg['file_ids']:
        offsets=read_json(root/f'reftx-offsets-dichasus-{file_id}.json')
        cpo,sto=np.asarray(offsets['cpo']),np.asarray(offsets['sto'])
        correction=np.exp(1j*(cpo[:,None]+2*np.pi*sto[:,None]*shifted/1024)).astype(np.complex64)[mapping]
        byfile=np.flatnonzero(index['file_number']==int(file_id[2:]))
        np.testing.assert_array_equal(index['raw_index'][byfile],np.arange(len(byfile)))
        seen=0
        for batch in iter_batches(root,file_id,mapping,cfg['batch_size'],shifted=True):
            dest=byfile[batch['raw_index']]
            np.testing.assert_array_equal(batch['timestamp_s'],index['timestamp_s'][dest])
            outputs=process(batch,correction,shifted,kd_h,kd_v,kc_h,kc_v,dual,normal)
            for key,values in outputs.items():
                if key not in storage:
                    storage[key]=np.empty((total,*values.shape[1:]),dtype=np.bool_ if values.dtype==bool else np.float32)
                storage[key][dest]=values
            seen+=len(dest)
        assert seen==len(byfile)
        sizes[file_id]=seen
        print(f'{file_id}: {seen:,} records estimated',flush=True)
    assert sum(sizes.values())==total and all(np.isfinite(a).all() for a in storage.values())
    np.testing.assert_allclose(storage['h_r_sub'],h_prior,atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(storage['h_r_pair'],rp_prior,atol=5e-6,rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(storage['m3_front_xyz'],axis=-1),1,atol=2e-7)
    np.savez_compressed(args.out/'aoa_estimates.npz',**index,**storage,frequency_hz=frequency,signed_frequency_bins=signed,spacing_m=spacing)
    checks={'record_counts':sizes,'records':total,'m3_disk_projection_count':int(storage['m3_disk_projected'].sum()),
            'horizontal_R_check_against_s3':True,'synthetic_direction_sign_and_wrap':True,'spacings_m':spacing.tolist()}
    (args.out/'estimator_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
