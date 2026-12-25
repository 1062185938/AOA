"""Offline read of positions only after frozen prediction snapshot."""
from setup import *
assert read(out/'freeze.json')['sha256']==sha(out/'predictions.npz')
os.environ['CUDA_VISIBLE_DEVICES']=''
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
d=loadz(out/'predictions.npz')
def decode(i,x):
    spec={'pos-tachy':tf.io.FixedLenFeature([],tf.string),'time':tf.io.FixedLenFeature([],tf.float32),'gt-interp-age-tachy':tf.io.FixedLenFeature([],tf.float32)}
    a=tf.io.parse_single_example(x,spec)
    return i,a['time'],tf.ensure_shape(tf.io.parse_tensor(a['pos-tachy'],tf.float64),(3,)),a['gt-interp-age-tachy']
native=np.full((len(d['time_s']),3),np.nan)
age=np.full(len(native),np.nan)
def check(f,ids,raw_ids,stamp):
    lut=np.full(max(raw_ids)+1,-1,np.int64)
    lut[raw_ids]=ids
    tab=tf.constant(lut)
    rr=tf.data.TFRecordDataset(str(source(f)),buffer_size=8388608).enumerate().take(len(lut))
    rr=rr.filter(lambda i,r:tf.gather(tab,i)>=0).map(decode,num_parallel_calls=2).batch(512).prefetch(2)
    for ix,ts,p,gt_age in rr.as_numpy_iterator():
        sel=lut[ix]
        np.testing.assert_array_equal(stamp[sel],ts)
        native[sel]=p
        age[sel]=gt_age
for f in [5,6]:
    ids=np.flatnonzero(d['file_number']==f)
    check(f,ids,d['raw_index'][ids],d['time_s'])
    print(f,len(ids),np.isfinite(native[ids]).all())
assert np.isfinite(native).all()
truth=native.copy()
truth[:,:2]=native[:,:2]@rotation
oldid=part()
train=oldid['original_train']
assert not np.isin(oldid['file_number'][train],[5,6]).any()
ref=np.load(A/'run01/truth_eval.npz')['ue_xyz_m']
stored=np.load(prepared/'UE_pos.npy')
gap=float(np.max(abs(stored[:,:2]-ref[:,:2]@rotation)))
assert gap<1e-6
class cKDTree:
    def __init__(self,x):
        self.x=x.astype('d')
    def query(self,y):
        ds=[];ii=[]
        for start in range(0,len(y),96):
            cost=np.sum((y[start:start+96,None]-self.x[None])**2,axis=-1)
            best=cost.argmin(1)
            ii.extend(best);ds.extend(np.sqrt(cost[np.arange(len(best)),best]))
        return np.array(ds),np.asarray(ii)
distance,nearest=cKDTree(stored[train,:2]).query(truth[:,:2])
ht,temporal=cKDTree(oldid['timestamp_s'][train,None]).query(d['time_s'][:,None])
np.savez_compressed(out/'labels.npz',xy=truth[:,:2],xyz_native=native,interp_age=age,distance=distance,neighbor=train[nearest],
                    nearest_time=ht,nearest_time_id=train[temporal],file_number=d['file_number'],raw_index=d['raw_index'],time_s=d['time_s'])
write('label_check',dict(prediction_sha256=sha(out/'predictions.npz'),records=len(native),old_rotation_max_m=gap,horizontal_nearest=True,ue_height=np.percentile(native[:,2],[0,50,100]).tolist(),calibration_fitted=False))
print('Offline truth complete',len(native),np.quantile(distance,[0,.5,.95,1]),flush=True)
