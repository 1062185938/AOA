"""Replay the original full calibration without UE labels on the fixed record keys."""
from pathlib import Path
import numpy as np, os, sys, json
os.environ['CUDA_VISIBLE_DEVICES']=''
here=Path(__file__).resolve().parent
out=here/'run01'
source=next(here.parent.glob('S7C1_*'))
os.chdir(source)
sys.path.insert(0,str(source))
from prepare import *
import inspect
assert 'pos-tachy' not in inspect.getsource(samples.__globals__['parse'])
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)
base=read_json((C/read_json(C/'config.json')['source'])/'config.json')
cfg=read_json(Path(base['s5a_dir'])/'config.json')
raw=Path(cfg['raw_dir'])
gd=Path(base['s1_dir'])
geo=read_json(gd/'geometry.json')
mapping,spacing,_,_=array_inputs(geo,gd/'adjacent_pairs.csv')
split=load_npz(C/'run01/split_indices.npz')
with np.load(cfg['s3_path']) as src:
    counts=np.bincount(src['file_number'])
orig=load_npz(Path(read_json(C/'config.json')['source'])/'run01/quality_observations.npz')
bins=orig['signed_bins']+512
kd=(2*np.pi/lightspeed*spacing[:,0,None,None]*orig['frequency_hz']).astype(np.float32)
kc=(2*np.pi/lightspeed*spacing[:,0,None]*geo['carrier_hz']).astype(np.float32)
obs=load_npz(Path(base['s5a_dir'])/'run01/observations.npz')
ref=np.load(Path(cfg['stride5_dir'])/'H.npy',mmap_mode='r')
legacy=np.empty_like(ref)
dircos=np.empty_like(obs['q_h'])
gate=np.empty_like(obs['h_pass'])
ind=np.zeros_like(gate)
g=read_json(source/'run01/inputs/complete.json')['threshold']
rngs={name:np.random.default_rng(np.random.SeedSequence([seed,10])) for name,seed in read_json('config.json')['noise_banks'].items() if name in ['test','validation']}
meta=load_npz(source/'run01/inputs/paired.npz')
x=np.load(source/'run01/inputs/H.npy',mmap_mode='r')
max_diff=0.
ang=(2*np.pi/1024*np.arange(1024)).astype(np.float32)
k=np.arange(1024,dtype=np.float32)
for f in [2,3,4]:
    dest=np.flatnonzero(split['file_number']==f)
    offsets=read_json(raw/f'reftx-offsets-dichasus-cf{f:02d}.json')
    cpo,sto=(np.asarray(offsets[key]) for key in ('cpo','sto'))
    full=np.exp(1j*(cpo[:,None]+2*np.pi*sto[:,None]*np.arange(1024)/1024)).astype(np.complex64)[mapping]
    cpo,sto=cpo[mapping],sto[mapping]
    local=np.exp(1j*((cpo-cpo[:,:1,:1])[...,None]+(sto-sto[:,:1,:1])[...,None]*ang)).astype(np.complex64)
    phase=tf.tensordot(tf.constant(offsets['sto']),2*np.pi*tf.range(1024,dtype=tf.float32)/1024.,axes=0)
    phase+=tf.constant(offsets['cpo'])[:,None]
    multiplier=tf.exp(tf.complex(0.,phase))
    lookup,batches=samples(raw,f,split['raw_index'][dest],counts[f],read_json(Path(base['s5d_dir'])/'config.json')['batch_size'])
    for rec,stamp,csi,snr in batches:
        ix=dest[lookup[rec]]
        np.testing.assert_array_equal(stamp,split['timestamp_s'][ix])
        t=tf.signal.fftshift(tf.constant(csi),axes=-1)
        step=tf.math.angle(tf.reduce_sum(t[:,:,1:]*tf.math.conj(t[:,:,:-1]),axis=(1,2)))
        z=t*tf.exp(tf.complex(0.,-step[:,None]*tf.range(1024,dtype=tf.float32)))[:,None,:]*multiplier
        legacy[ix]=tf.signal.fftshift(tf.signal.ifft(tf.signal.fftshift(z,axes=-1)),axes=-1).numpy()[:,mapping.ravel(),507:520]
        a=fftshift(csi[:,mapping],axes=-1)
        res=observe(a*full,snr[:,mapping],bins,kd,kc,base['q1_thresholds'])
        dircos[ix]=res['q_h']
        gate[ix]=res['u0']
        power=np.mean(abs(a[...,bins])**2,axis=-1).mean(axis=(2,3))
        for name,slot in [('test',11),('validation',12)]:
            keep=meta['group'][ix]==name
            if not keep.any():continue
            src=a[keep]
            row=ix[keep]
            sig=np.sqrt(power[keep]*np.power(np.float32(10),-np.asarray(read_json('config.json')['snr_db'],np.float32)[meta['ap_levels'][row]]/10))
            noisy,_=common_sto((src+noise(rngs[name],src.shape)*sig[...,None,None,None])*local,k)
            taps=cir_metrics(noisy,507,520,512)[0].reshape(len(row),32,13)
            max_diff=max(max_diff,float(np.abs(taps-x[slot,row]).max()))
            est=observe(noisy,snr[keep][:,mapping],bins,kd,kc,base['q1_thresholds'])
            ind[row]=(est['mean_r_sub']>=g['R_sub'])&(est['r_pair']>=g['R_pair'])
    print('Reconstructed',f,flush=True)
np.save(out/'independent_mask.npy',ind)
def feat(z):
    mag=abs(z.reshape(len(z),-1))
    return mag/np.linalg.norm(mag,axis=1,keepdims=True)
def diff(a,b):
    return dict(different=int(np.count_nonzero(a!=b)),max_abs=float(np.max(abs(a-b))),mean_abs=float(np.mean(abs(a-b))))
d=dict(teacher=diff(dircos,obs['q_h']),gate_changes=int(np.sum(gate!=obs['h_pass'])),features=diff(feat(legacy),feat(ref)),
       taps=diff(legacy,ref),independent_tap_max=max_diff,independent_no_ap=int((~ind[split['test']].any(1)).sum()))
print(d,flush=True)
(out/'original_replay.json').write_text(json.dumps(d,indent=2))
