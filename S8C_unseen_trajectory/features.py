"""No UE labels are decoded here. tf.data retains raw and filtered record keys."""
from setup import *
srcdir=C
os.chdir(srcdir)
sys.path.insert(0,str(srcdir))
from prepare import *
import inspect,time
assert 'pos-tachy' not in inspect.getsource(samples.__globals__['parse'])
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)
base=read_json((stage('S6C')/read_json(stage('S6C')/'config.json')['source'])/'config.json')
cfg=read_json(Path(base['s5a_dir'])/'config.json')
raw=Path(cfg['raw_dir'])
gd=Path(base['s1_dir'])
geo=read_json(gd/'geometry.json')
mapping,spacing,_,_=array_inputs(geo,gd/'adjacent_pairs.csv')
split=load_npz(stage('S6C')/'run01/split_indices.npz')

from setup import here,out,stage,write,rawmap,offset,source,part,prepared
assert read(here/'run01/lock.json')['holdout']==[5,6]
assert raw.resolve()==source(5).parent.resolve()
np.testing.assert_array_equal(mapping,rawmap)
orig=load_npz(Path(read_json(C/'config.json')['source'])/'run01/quality_observations.npz')
bins=orig['signed_bins']+512
freq=orig['frequency_hz']
kd=(2*np.pi/lightspeed*spacing[:,0,None,None]*freq).astype(np.float32)
kc=(2*np.pi/lightspeed*spacing[:,0,None]*geo['carrier_hz']).astype(np.float32)
k=np.arange(1024,dtype=np.float32)
angular=(2*np.pi/1024*np.arange(1024)).astype(np.float32)
assert len(bins)==128
gates=base['q1_thresholds']
g=read_json(srcdir/'run01/inputs/complete.json')['threshold']
assert list(gates)==[.9,.8,10]
def pipeline(f):
    offsets=read_json(offset(f))
    cpo,sto=(np.asarray(offsets[key]) for key in ('cpo','sto'))
    full=np.exp(1j*(cpo[:,None]+2*np.pi*sto[:,None]*np.arange(1024)/1024)).astype(np.complex64)[mapping]
    cpo,sto=cpo[mapping],sto[mapping]
    local=np.exp(1j*((cpo-cpo[:,:1,:1])[...,None]+(sto-sto[:,:1,:1])[...,None]*angular)).astype(np.complex64)
    phase=tf.tensordot(tf.constant(offsets['sto']),2*np.pi*tf.range(1024,dtype=tf.float32)/1024.,axes=0)
    phase+=tf.constant(offsets['cpo'])[:,None]
    multiplier=tf.exp(tf.complex(0.,phase))

    return full,local,multiplier
def global_csi(csi,mult):
    t=tf.signal.fftshift(tf.constant(csi),axes=-1)
    inc=tf.math.angle(tf.reduce_sum(t[:,:,1:]*tf.math.conj(t[:,:,:-1]),axis=(1,2)))
    z=t*tf.exp(tf.complex(0.,-inc[:,None]*tf.range(1024,dtype=tf.float32)))[:,None,:]*mult
    impulse=tf.signal.fftshift(tf.signal.ifft(tf.signal.fftshift(z,axes=-1)),axes=-1)
    power=tf.reshape(tf.square(tf.abs(tf.gather(impulse[:,:,504:552],mapping.ravel(),axis=1))),(-1,4,8,48))
    time_axis=tf.range(48,dtype=tf.float32)/tf.cast(geo['bandwidth_hz'],tf.float32)
    norm=tf.reduce_sum(power,axis=3)
    avg=tf.reduce_sum(power*time_axis,axis=3)/norm
    spread=tf.sqrt(tf.reduce_sum(power*tf.square(time_axis-avg[...,None]),axis=3)/norm)
    good=tf.reduce_all(spread<2e-7,axis=(1,2))
    return impulse.numpy()[:,mapping.ravel(),507:520],good.numpy(),spread.numpy().max((1,2))
def transform(csi,snr,full,local):
    field=fftshift(csi[:,mapping],axes=-1)
    res=observe(field*full,snr[:,mapping],bins,kd,kc,gates)
    local_field,_=common_sto(field*local,k)
    taps,stat=cir_metrics(local_field,507,520,512)
    loc=observe(local_field,snr[:,mapping],bins,kd,kc,gates)
    return dict(local=taps.reshape(len(field),32,13),q=res['q_h'],gate=res['u0'],r_sub=res['mean_r_sub'],r_pair=res['r_pair'],snr=res['snr_db'],
               q_local=loc['q_h'],local_gate=(loc['mean_r_sub']>=g['R_sub'])&(loc['r_pair']>=g['R_pair']),energy=stat['energy_retention'])
def scan():
    basekeys=part()
    hist=load_npz(A/'run01/observations.npz')
    legacy=np.load(prepared/'H.npy',mmap_mode='r')
    local=np.load(srcdir/'run01/inputs/H.npy',mmap_mode='r')
    encoded=np.load(srcdir/'run01/inputs/paired.npz')
    quality=np.load(stage('S6C')/'run01/inputs/direction_observations.npz')
    ref=quality['q_h'][list(quality['conditions']).index('measured')]
    evidence=[]
    counts={};rejected=[];cursor=0;storage=[];prior_keys=set()
    parse=samples.__globals__['parse']
    for f in range(2,7):
        t0=time.monotonic()
        full,relative,phase=pipeline(f)
        if f<5:
            ids=np.where(basekeys['file_number']==f)[0]
            choose=np.unique(np.r_[ids[:9],ids[len(ids)//2:len(ids)//2+10],ids[-10:]])
            prior_keys.update(basekeys['timestamp_s'][ids].tolist())
            z=basekeys['raw_index'][choose]
            lookup=np.full(z.max()+1,-1,int);lookup[z]=np.arange(len(z))
            # Only consume through the last required reference without looking up later records.
            dataset=tf.data.TFRecordDataset(str(source(f))).enumerate().take(int(z.max())+1)
            take=np.zeros(int(z.max())+1,bool);take[z]=True
            allowed=tf.constant(take)
            batches=dataset.filter(lambda i,v: tf.gather(allowed,i)).map(parse,num_parallel_calls=2).batch(32).as_numpy_iterator()
        else:
            dataset=tf.data.TFRecordDataset(str(source(f)),buffer_size=16*1024**2)
            print('RAW KEYS',f,list(tf.train.Example.FromString(next(iter(dataset)).numpy()).features.feature),flush=True)
            batches=dataset.enumerate().map(parse,num_parallel_calls=3).batch(32).prefetch(2).as_numpy_iterator()
        N=0;reject=0;before=cursor
        for rec,stamp,field,snr in batches:
            N+=len(stamp)
            x,good,spread=global_csi(field,phase)
            if f<5:
                rows=choose[lookup[rec]]
                np.testing.assert_array_equal(stamp,basekeys['timestamp_s'][rows])
                assert good.all()
                v=transform(field,snr,full,relative)
                evidence.append(dict(file=int(f),count=len(rows),global_taps=float(abs(x-legacy[rows]).max()),
                    local_taps=float(abs(v['local']-local[0,rows]).max()),q=float(abs(hist['q_h'][rows]-v['q']).max()),
                    local_m2=float(abs(ref[rows]-v['q_local']).max()),q1_changes=int(np.sum(hist['h_pass'][rows]!=v['gate'])),
                    local_gate_changes=int(np.sum(encoded['w'][0,rows]!=v['local_gate']))))
                del v
                continue
            reject+=int(sum(~good))
            for j in np.flatnonzero(~good):
                rejected.append(dict(file=f,raw_index=int(rec[j]),timestamp_s=float(stamp[j]),spread=float(spread[j])))
            filtered=cursor+np.cumsum(good)-1
            take=good&(filtered%5==0)
            cursor+=int(good.sum())
            if not take.any():continue
            res=transform(field[take],snr[take],full,relative)
            storage.append(dict(file_number=np.full(take.sum(),f),time_s=stamp[take],raw_index=rec[take],kept_index=filtered[take],global_cir=x[take],spread_s=spread[take],**res))
            if N%4096==0:print(f,N,round(time.monotonic()-t0,1),flush=True)
        if f<5:
            print('History',f,evidence[-1],flush=True)
            assert N==len(z)
            continue
        counts[f]=dict(records=N,rejected=reject,window_start=before%5,passed=cursor-before,stride5=sum(len(it['time_s']) for it in storage if it['file_number'][0]==f))
        print('Held-out',f,counts[f],flush=True)
    assert all(i['global_taps']<1e-3 and i['local_taps']<1e-4 and i['q']<1e-4 and i['local_m2']<1e-5 and i['q1_changes']==i['local_gate_changes']==0 for i in evidence)
    a={k:np.concatenate([r[k] for r in storage],axis=0) for k in storage[0]}
    assert np.all(a['kept_index']==np.arange(0,cursor,5))
    seq=np.argsort(a['time_s'])
    a={k:v[seq] for k,v in a.items()}
    for k,u in a.items():assert np.isfinite(u).all(),k
    assert len(set(zip(a['file_number'],a['raw_index'])))==len(seq)
    assert not prior_keys.intersection(a['time_s'].tolist())
    np.savez_compressed(out/'features.npz',**a)
    write('raw_audit',dict(sizes=counts,filter_failure=rejected,retained=len(seq),legacy=evidence,parser=inspect.getsource(parse),bins=bins.tolist(),
          gt_parsed=False,overlap_old_timestamp=0))
    print('Prepared all',len(seq),flush=True)
if __name__=='__main__':scan()
