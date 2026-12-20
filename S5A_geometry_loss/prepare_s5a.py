"""Join saved CSI-only directions to stride5 and recover calibrated pair phases."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def unit(z):
    amplitude=np.abs(z)
    assert np.all(np.isfinite(amplitude)&(amplitude>0))
    return z/amplitude


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cfg=read_json(args.config)
    s1=Path(cfg['s1_dir']).resolve()
    sys.path.insert(0,str(s1))
    from read_s1 import parse_record

    geometry=read_json(s1/'run01/geometry.json')
    mapping=np.array([ap['channels'] for ap in geometry['aps']])
    inverse=np.argsort(mapping.ravel())
    s4=Path(cfg['s4_dir'])
    cols=('file_number','raw_index','timestamp_s','stride5_index','stride5_s3_split')
    fields=('m2_u_h','m2_u_h_center','m3_u_v','m3_u_v_center','m3_disk_projected','m3_front_xyz','m3_back_xyz',
            'h_r_sub','v_r_sub','h_r_pair','v_r_pair','ap_snr','v_snr','h_snr')
    with np.load(s4/'aoa_estimates.npz',allow_pickle=False) as saved:
        ids=saved['stride5_index']
        selected=np.flatnonzero(ids>=0)
        selected=selected[np.argsort(ids[selected])]
        obs={name:saved[name][selected] for name in (*cols,*fields)}
        signed=saved['signed_frequency_bins']
        frequency=saved['frequency_hz']
        old_file=saved['file_number']
    N=len(selected)
    np.testing.assert_array_equal(obs['stride5_index'],np.arange(16681))
    np.testing.assert_array_equal(signed,np.r_[np.arange(-64,0),np.arange(1,65)])
    with np.load(cfg['s3_path'],allow_pickle=False) as s3:
        for key in cols:
            np.testing.assert_array_equal(obs[key],s3[key][selected])
        horizontal_prior=s3['phase_rad'][selected,2]
        np.testing.assert_array_equal(frequency,s3['frequency_hz'])
    processed=Path(cfg['stride5_dir'])
    np.testing.assert_array_equal(obs['timestamp_s'],np.load(processed/'timestamps.npy'))
    stored=np.load(processed/'H.npy',mmap_mode='r')
    assert stored.shape==(N,32,13) and stored.dtype==np.complex64
    src=Path(cfg['preprocessing_source'])
    text=src.read_text()
    assert 'ang = np.pi / 15' in text and 'cut_out_taps(507, 520)' in text
    angle=np.pi/15
    transform=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    center=np.array([ap['center_m'] for ap in geometry['aps']])
    mapped=center.copy()
    mapped[:,:2]=mapped[:,:2]@transform
    np.testing.assert_allclose(mapped,np.load(processed/'AP_pos.npy'),atol=1e-12)
    args.out.mkdir(parents=True,exist_ok=False)
    raw=Path(cfg['raw_dir'])
    bins=signed+512
    phase_v=np.empty((N,4,4),np.float32)
    probes=[]
    for file in (2,3,4):
        tag=f'cf{file:02d}'
        offset=read_json(raw/f'reftx-offsets-dichasus-{tag}.json')
        cpo,sto=np.asarray(offset['cpo']),np.asarray(offset['sto'])
        full_correction=np.exp(1j*(cpo[:,None]+2*np.pi*sto[:,None]*np.arange(1024)/1024))
        correction=full_correction[:,bins].astype(np.complex64)[mapping]
        destinations=np.flatnonzero(obs['file_number']==file)
        record_to_dest=np.full(int((old_file==file).sum()),-1,dtype=np.int64)
        record_to_dest[obs['raw_index'][destinations]]=destinations
        keep=tf.constant(record_to_dest>=0)
        data=tf.data.TFRecordDataset(str(raw/f'dichasus-{tag}.tfrecords')).enumerate()
        data=data.filter(lambda i,_:tf.gather(keep,i)).map(parse_record,num_parallel_calls=2)
        data=data.batch(cfg['prepare_batch_size']).prefetch(1)
        seen=0
        for batch in data.as_numpy_iterator():
            dest=record_to_dest[batch['raw_index']]
            np.testing.assert_array_equal(batch['timestamp_s'],obs['timestamp_s'][dest])
            shifted=np.fft.fftshift(batch['csi'],axes=-1)
            z=shifted[:,mapping][...,bins]*correction
            h=unit(z[:,:,:,1:]*z[:,:,:,:-1].conj()).mean(axis=-1).reshape(-1,4,6)
            v=unit(z[:,:,0]*z[:,:,1].conj()).mean(axis=-1)
            assert np.max(np.abs(np.angle(h*np.exp(-1j*horizontal_prior[dest]))))<1e-4
            np.testing.assert_allclose(np.abs(v),obs['v_r_sub'][dest],atol=1e-6)
            phase_v[dest]=np.angle(v)
            if seen==0:
                x=shifted[0].astype(np.complex128)
                inc=np.angle(np.sum(x[:,1:]*x[:,:-1].conj()))
                calibrated=x*np.exp(-1j*inc*np.arange(1024))*full_correction
                impulse=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(calibrated,axes=-1),axis=-1),axes=-1)
                expected=impulse[mapping.ravel(),507:520]
                error=float(np.linalg.norm(expected-stored[dest[0]])/np.linalg.norm(stored[dest[0]]))
                assert error<0.003
                probes.append(dict(file=tag,stride5_index=int(dest[0]),relative_complex_tap_error=error))
            seen+=len(dest)
        assert seen==len(destinations)
        print(f'{tag}: {seen} stride5 records aligned',flush=True)
    obs['h_phase_pairs']=horizontal_prior
    obs['v_phase_pairs']=phase_v
    obs['phase_h']=np.angle(np.exp(1j*horizontal_prior).mean(axis=-1))
    obs['phase_v']=np.angle(np.exp(1j*phase_v).mean(axis=-1))
    obs['q_h']=obs['m2_u_h'][...,0]
    obs['q_v']=obs['m3_u_v']
    horizontal_gate=cfg['horizontal_gate']
    vertical_gate=read_json(s4/'evaluation_summary.json')['selected_vertical_thresholds']
    assert set(vertical_gate)=={'v_mean_r_sub','v_r_pair','v_snr'}
    obs['h_quality']=obs['h_r_sub'].mean(axis=-1)
    obs['v_quality']=obs['v_r_sub'].mean(axis=-1)
    obs['h_pass']=(obs['h_quality']>=horizontal_gate[0])&(obs['h_r_pair']>=horizontal_gate[1])&(obs['ap_snr']>=horizontal_gate[2])
    obs['v_pass']=(obs['v_quality']>=vertical_gate['v_mean_r_sub'])&(obs['v_r_pair']>=vertical_gate['v_r_pair'])&(obs['v_snr']>=vertical_gate['v_snr'])
    with np.load(s4/'evaluation_reference_and_masks.npz',allow_pickle=False) as check:
        np.testing.assert_array_equal(obs['h_pass'],check['s3_horizontal'][selected])
        np.testing.assert_array_equal(obs['h_pass']&obs['v_pass'],check['validated_hv'][selected])
    h0=obs['m2_u_h_center'][...,0]
    v0=obs['m3_u_v_center']
    obs['endfire_h']=(obs['q_h']*h0<0)&(np.minimum(np.abs(obs['q_h']),np.abs(h0))>0.9)
    obs['endfire_v']=(obs['q_v']*v0<0)&(np.minimum(np.abs(obs['q_v']),np.abs(v0))>0.9)
    assert np.isfinite(obs['q_h']).all() and np.isfinite(obs['q_v']).all()
    assert np.max(np.abs(obs['q_h']))<=1.000001 and np.max(np.abs(obs['q_v']))<=1.000001
    np.savez_compressed(args.out/'observations.npz',**obs,frequency_hz=frequency,signed_bins=signed)
    # Separate truth file is consumed only by offline evaluation and the explicit Oracle.
    with np.load(cfg['s3_path'],allow_pickle=False) as gt:
        xyz=gt['ue_xyz_m'][selected]
    old=np.load(processed/'UE_pos.npy')
    np.testing.assert_allclose(xyz[:,:2]@transform,old[:,:2],atol=1e-12)
    np.testing.assert_allclose(xyz[:,2],old[:,2],atol=1e-12)
    np.savez_compressed(args.out/'truth_eval.npz',ue_xyz_m=xyz,stride5_index=obs['stride5_index'])
    meta={'stride5_records':N,'aligned_by':'exact timestamp, file and zero-based raw index',
          'split_counts':np.bincount(obs['stride5_s3_split'],minlength=3).tolist(),
          'horizontal_thresholds':horizontal_gate,'vertical_thresholds':vertical_gate,
          'complex_feature_probes':probes,'legacy_rotation':transform.tolist(),
          'preprocessing_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
    (args.out/'alignment.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)


if __name__=='__main__':
    main()
