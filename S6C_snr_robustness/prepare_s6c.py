"""Build exact, paired Local CIR features for the requested AWGN conditions."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift
import tensorflow as tf

sys.path.insert(0,str(Path('../S6A_quality_diagnosis').resolve()))
from prepare_s6a import C, array_inputs, common_sto, load_npz, read_json, samples
from estimate_s4 import coherence, estimate_cosine, phasor
from prepare_e1 import cir_metrics


def noise(rng, shape):
    r=rng.standard_normal((*shape,2),dtype=np.float32)
    return (r[...,0]+1j*r[...,1])*np.float32(2**-.5)


def observe(field,snr,bins,kd,kc,gates):
    cfr=field[...,bins]
    z=phasor((cfr[:,:,:,1:]*cfr[:,:,:,:-1].conj()).reshape(len(field),4,6,len(bins)))
    r_sub,r_pair=coherence(z)
    q,_=estimate_cosine(z.mean(axis=2,keepdims=True),kd,kc)
    r_mean=r_sub.mean(axis=-1)
    med=np.median(snr,axis=(2,3))
    phase=(r_mean>=gates[0])&(r_pair>=gates[1])
    return dict(q_h=q[...,0],mean_r_sub=r_mean,r_pair=r_pair,snr_db=med,u0=phase&(med>=gates[2]),u2=phase)


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg=read_json('config.json')
    s6a=Path(cfg['source'])
    s6b=Path(cfg['quality_source'])
    source=read_json(s6a/'config.json')
    s5a=read_json(Path(source['s5a_dir'])/'config.json')
    s5d=Path(source['s5d_dir'])
    geo_dir=Path(source['s1_dir'])
    geometry=read_json(geo_dir/'geometry.json')
    mapping,spacing,_,_=array_inputs(geometry,geo_dir/'adjacent_pairs.csv')
    archived=load_npz(s6a/'run01/quality_observations.npz')
    split=load_npz(s5d/'run01/split_indices.npz')
    keys=('file_number','raw_index','timestamp_s','stride5_index','train','validation','test','original_train')
    for key in keys:
        np.testing.assert_array_equal(split[key],archived[key])
    n=len(split['stride5_index'])
    np.testing.assert_array_equal(split['stride5_index'],np.arange(16681))
    np.testing.assert_array_equal(archived['signed_bins'],np.r_[np.arange(-64,0),np.arange(1,65)])
    frequency=archived['frequency_hz']
    bins=archived['signed_bins']+512
    kd=(2*np.pi/C*spacing[:,0,None,None]*frequency).astype(np.float32)
    kc=(2*np.pi/C*spacing[:,0,None]*geometry['carrier_hz']).astype(np.float32)
    k=np.arange(1024,dtype=np.float32)
    angular=(2*np.pi/1024*np.arange(1024)).astype(np.float32)
    gates=source['q1_thresholds']
    assert gates==[.9,.8,10]
    main=cfg['main_conditions']
    secondary=cfg['independent_conditions']
    states=dict(main,**secondary)
    original=list(archived['conditions'])
    reuse={'measured':s5d/'run01/local/H.npy','snr10':s6b/'run01/snr10_local_H.npy'}
    h_reference=np.load(reuse['snr10'],mmap_mode='r')
    root=Path(cfg['output'])
    inputs=root/'inputs'
    inputs.mkdir(parents=True,exist_ok=True)
    features={c:np.lib.format.open_memmap(inputs/f'{c}_H.npy',mode='w+',dtype=np.complex64,shape=(n,32,13))
              for c in states if c not in reuse}
    obs={c:{} for c in states}
    raw=Path(s5a['raw_dir'])
    with np.load(s5a['s3_path'],allow_pickle=False) as d:
        file_counts=np.bincount(d['file_number'])
    rng=np.random.default_rng(source['noise_seed'])
    independent=np.random.default_rng(cfg['independent_seed'])
    batch_size=read_json(s5d/'config.json')['batch_size']
    scanned={}
    for file_id in (2,3,4):
        dest=np.flatnonzero(split['file_number']==file_id)
        offsets=read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo,sto=(np.asarray(offsets[key])[mapping] for key in ('cpo','sto'))
        cpo-=cpo[:,:1,:1].copy()
        sto-=sto[:,:1,:1].copy()
        correction=np.exp(1j*(cpo[...,None]+sto[...,None]*angular)).astype(np.complex64)
        table,batches=samples(raw,file_id,split['raw_index'][dest],file_counts[file_id],batch_size)
        seen=0
        for record,stamp,csi,snr in batches:
            ix=dest[table[record]]
            assert (table[record]>=0).all()
            np.testing.assert_array_equal(stamp,split['timestamp_s'][ix])
            raw_cfr=fftshift(csi[:,mapping],axes=-1)
            raw_snr=snr[:,mapping]
            chan_power=np.mean(np.abs(raw_cfr[...,bins])**2,axis=-1)
            ap_power=chan_power.mean(axis=(2,3))
            orig_noise=chan_power/(1+np.power(10.,raw_snr/10.))
            signal=chan_power-orig_noise
            original_noise=noise(rng,raw_cfr.shape)
            extra_noise=noise(independent,raw_cfr.shape)
            np.testing.assert_array_equal(np.mean(np.abs(original_noise[...,bins])**2,axis=(2,3,4)),
                                          archived['ap_realized_unit_noise_power'][0,ix])
            for condition,db in states.items():
                if db is None:
                    values={k:archived[f'ap_{name}'][0,ix] for k,name in
                            [('q_h','q_h'),('mean_r_sub','mean_r_sub'),('r_pair','r_pair'),('snr_db','snr_db'),('u0','q1')]}
                    values['u2']=(values['mean_r_sub']>=gates[0])&(values['r_pair']>=gates[1])
                else:
                    variance=ap_power*np.float32(10**(-db/10))
                    added=extra_noise if condition in secondary else original_noise
                    sample=raw_cfr+added*np.sqrt(variance)[...,None,None,None]
                    snr_db=10*np.log10(signal/(orig_noise+variance[...,None,None]))
                    field,_=common_sto(sample*correction,k)
                    values=observe(field,snr_db,bins,kd,kc,gates)
                    taps,_=cir_metrics(field,507,520,512)
                    taps=taps.reshape(len(ix),32,13)
                    if condition=='snr10':
                        np.testing.assert_array_equal(taps,h_reference[ix])
                    else:
                        features[condition][ix]=taps
                    if condition in original:
                        ci=original.index(condition)
                        np.testing.assert_array_equal(variance,archived['ap_injected_variance'][ci,ix])
                        for key,save in [('q_h','q_h'),('mean_r_sub','mean_r_sub'),('r_pair','r_pair'),('snr_db','snr_db'),('u0','q1')]:
                            np.testing.assert_array_equal(values[key],archived[f'ap_{save}'][ci,ix])
                for key,value in values.items():
                    if key not in obs[condition]:
                        obs[condition][key]=np.empty((n,4),value.dtype)
                    obs[condition][key][ix]=value
            seen+=len(ix)
        assert seen==len(dest)
        scanned[f'cf{file_id:02d}']=seen
        print(f'cf{file_id:02d}: {seen:,} records aligned in nine conditions',flush=True)
    for h in features.values():
        h.flush()
        assert np.isfinite(h).all()
    fields={k:np.stack([d[k] for d in obs.values()]) for k in obs['measured']}
    assert all(np.isfinite(a).all() for a in fields.values())
    np.savez_compressed(inputs/'direction_observations.npz',conditions=list(states),**fields,**{k:split[k] for k in keys})
    track={c:str((reuse[c] if c in reuse else inputs/f'{c}_H.npy').resolve()) for c in states}
    meta=dict(records=n,scanned=scanned,exact_s6a_shared_noise_and_angles=True,exact_s6b2_10db_features=True,
              primary_seed=source['noise_seed'],independent_seed=cfg['independent_seed'],feature_paths=track,
              q1_thresholds=gates,truth_used=False)
    (root/'preparation.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(meta,flush=True)


if __name__=='__main__':
    main()
