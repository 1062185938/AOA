"""Generate CSI views before AP-local delay correction, preserving source record keys."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import sys,time,json,hashlib
import numpy as np
from numpy.fft import fftshift

here=Path(__file__).resolve().parent
C=here.parent/'S6C_snr_robustness'
B=here.parent/'S7B2_snr_blind_direction_screening'/'run01'
sys.path.insert(0,str(C))
from prepare_s6c import (tf,read_json,load_npz,C as lightspeed,array_inputs,noise,observe,
                         common_sto,cir_metrics,samples)


def main():
    start=time.monotonic()
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg=read_json('config.json')
    out=here/cfg['output']/'inputs'
    out.mkdir(exist_ok=True,parents=True)
    prep=read_json(C/'run01/preparation.json')
    base=read_json((C/read_json(C/'config.json')['source'])/'config.json')
    # Historical relative paths are relative to the S6-C sibling directories.
    raw_cfg=read_json(Path(base['s5a_dir'])/'config.json')
    raw=Path(raw_cfg['raw_dir'])
    gd=Path(base['s1_dir'])
    geo=read_json(gd/'geometry.json')
    mapping,spacing,_,_=array_inputs(geo,gd/'adjacent_pairs.csv')
    split=load_npz(C/'run01/split_indices.npz')
    obs=load_npz(C/'run01/inputs/direction_observations.npz')
    uniform=read_json(B/'selection.json')['formal']['Uniform']
    gate=read_json(B/'candidate_parameters.json')[uniform]
    assert uniform=='Uniform_L25_L50'
    stored=load_npz(B/'homogeneous/masks.npz')
    prior_split=load_npz(B/'homogeneous/split_indices.npz')
    clean_i=list(obs['conditions']).index('measured')
    old=stored['masks'][list(stored['states']).index('measured'),list(stored['candidates']).index(uniform)]
    for key in ('train','validation','test','original_train','stride5_index','file_number','raw_index','timestamp_s'):
        np.testing.assert_array_equal(split[key],obs[key])
        np.testing.assert_array_equal(split[key],prior_split[key])
    n=len(split['test'])+len(split['original_train'])
    assert n==16681 and len(set(cfg['noise_banks'].values()))==4
    assert len(np.unique(np.column_stack((split['file_number'],split['raw_index'])),axis=0))==n
    assert len(np.unique(np.concatenate([split[k] for k in ['train','validation','test']])))==n
    np.testing.assert_array_equal(np.sort(np.r_[split['train'],split['validation']]),split['original_train'])
    original=load_npz(Path(read_json(C/'config.json')['source'])/'run01/quality_observations.npz')
    bins=original['signed_bins']+512
    freq=original['frequency_hz']
    kd=(2*np.pi/lightspeed*spacing[:,0,None,None]*freq).astype(np.float32)
    kc=(2*np.pi/lightspeed*spacing[:,0,None]*geo['carrier_hz']).astype(np.float32)
    k=np.arange(1024,dtype=np.float32)
    angular=(2*np.pi/1024*np.arange(1024)).astype(np.float32)
    def screen(sub,pair):
        return (sub>=gate['R_sub'])&(pair>=gate['R_pair'])
    np.testing.assert_array_equal(old,screen(obs['mean_r_sub'][clean_i],obs['r_pair'][clean_i]))
    with np.load(raw_cfg['s3_path'],allow_pickle=False) as d:
        file_counts=np.bincount(d['file_number'])
    assert not set(cfg['noise_banks'].values()) & {base['noise_seed'],prep['independent_seed']}
    seeds=np.random.SeedSequence
    rngs={(name,i):np.random.default_rng(seeds([v,i])) for name,v in cfg['noise_banks'].items() for i in range(5)}
    x=np.lib.format.open_memmap(out/'H.npy',mode='w+',dtype=np.complex64,shape=(13,n,32,13))
    x[0]=np.load(prep['feature_paths']['measured'])
    q=np.zeros((11,n,4),np.float32)
    w=np.zeros_like(q,dtype=bool)
    q[0]=obs['q_h'][clean_i]
    w[0]=old
    group=np.full(n,'train0',dtype='U10')
    group[split['validation']]='validation'
    group[split['test']]='test'
    # View slots 1:6 use independent held-out banks on validation and test records.
    # Slots 6:11 are second training realizations, valid for original_train only.
    # Slots 11 and 12 are held-out, AP-independent test and validation views.
    mixed=np.random.default_rng(cfg['ap_assignment_seed']).integers(5,size=(n,4))
    x[6:11]=0
    x[11:]=0
    seen=np.zeros(n,int)
    for f in (2,3,4):
        dest=np.flatnonzero(split['file_number']==f)
        offsets=read_json(raw/f'reftx-offsets-dichasus-cf{f:02d}.json')
        cpo,sto=(np.asarray(offsets[key])[mapping] for key in ('cpo','sto'))
        cpo-=cpo[:,:1,:1].copy()
        sto-=sto[:,:1,:1].copy()
        cal=np.exp(1j*(cpo[...,None]+sto[...,None]*angular)).astype(np.complex64)
        lookup,batches=samples(raw,f,split['raw_index'][dest],file_counts[f],read_json(Path(base['s5d_dir'])/'config.json')['batch_size'])
        for rec,stamp,csi,snr in batches:
            ix=dest[lookup[rec]]
            np.testing.assert_array_equal(stamp,split['timestamp_s'][ix])
            seen[ix]+=1
            a=fftshift(csi[:,mapping],axes=-1)
            power=np.mean(np.abs(a[...,bins])**2,axis=-1).mean(axis=(2,3))
            for name in cfg['noise_banks']:
                keep=group[ix]==name if name!='train1' else group[ix]!='test'
                if not keep.any():continue
                src=a[keep]
                row=ix[keep]
                for tier,db in enumerate(cfg['snr_db']):
                    j=1+tier+5*(name=='train1')
                    h=src+noise(rngs[name,tier],src.shape)*np.sqrt(power[keep]*np.float32(10**(-db/10)))[...,None,None,None]
                    field,_=common_sto(h*cal,k)
                    taps,_=cir_metrics(field,507,520,512)
                    x[j,row]=taps.reshape(len(row),32,13)
                    d=observe(field,np.zeros(src.shape[:-1],np.float32),bins,kd,kc,base['q1_thresholds'])
                    q[j,row]=d['q_h']
                    w[j,row]=screen(d['mean_r_sub'],d['r_pair'])
                if name in ('test','validation'):
                    # A new sample of noise for the independent-AP condition.
                    sig=np.sqrt(power[keep]*np.power(np.float32(10),-np.asarray(cfg['snr_db'],np.float32)[mixed[row]]/10))
                    if name+'_ap' not in rngs:
                        rngs[name+'_ap']=np.random.default_rng(seeds([cfg['noise_banks'][name],10]))
                    field,_=common_sto((src+noise(rngs[name+'_ap'],src.shape)*sig[...,None,None,None])*cal,k)
                    x[11 if name=='test' else 12,row]=cir_metrics(field,507,520,512)[0].reshape(len(row),32,13)
        x.flush()
        print('Aligned',f,len(dest),round(time.monotonic()-start,1),flush=True)
    assert (seen==1).all() and np.isfinite(x).all() and np.isfinite(q).all()
    for j in range(1,6):
        assert np.all(np.any(x[j]!=x[0],axis=(1,2)))
    for split_key,bank in [('train','train0'),('validation','validation'),('test','test')]:
        assert (group[split[split_key]]==bank).all()
    assert not x[6:11,split['test']].any()
    assert all(np.any(x[t,split[k]],axis=(1,2)).all() for k,t in [('test',11),('validation',12)])
    np.savez_compressed(out/'paired.npz',q=q,w=w,group=group,ap_levels=mixed,**split)
    manifest=dict(data='Local CIR, measured and added complex AWGN',levels=cfg['snr_db'],record_count=n,
                  threshold=gate,scan_views=[1,2,3,4,5,6,7,8,9,10],formal_views=[1,2,3,4,5,6,7,8,9,10],
                  assignment='primary noise stream by split, extra train1 only for original_train; independent mixed AP evaluation streams',
                  bank_seeds=cfg['noise_banks'],geometry_target='M2',angle_gates='S7B2 Uniform',stride5_key_check=True,
                  seconds=time.monotonic()-start,truth_used=False)
    (out/'complete.json').write_text(json.dumps(manifest,indent=2))
    print('View preparation complete',manifest,flush=True)


if __name__=='__main__':
    main()
