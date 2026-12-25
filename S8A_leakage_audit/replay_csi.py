"""Independent read-only replay, with UE position excluded from TFRecord parsing."""
from pathlib import Path
import os, sys, time, json, hashlib
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
here=Path(__file__).resolve().parent
source=here.parent/'S7C1_multiview_consistency'
folder=here/'run01'
folder.mkdir(exist_ok=True)
out=folder/'recomputed'
out.mkdir(exist_ok=True)
os.chdir(source)
sys.path.insert(0,str(source))
src=(source/'prepare.py').read_text()
code=src.replace("out=here/cfg['output']/'inputs'","out=audit_out")
assert code!=src
code=code.replace("            for name in cfg['noise_banks']:", """            # Reconstruct measured M2 and Uniform from raw CSI, too.
            clean,_=common_sto(a*cal,k)
            measured=observe(clean,np.zeros(a.shape[:-1],np.float32),bins,kd,kc,base['q1_thresholds'])
            q[0,ix]=measured['q_h']
            w[0,ix]=screen(measured['mean_r_sub'],measured['r_pair'])
            x[0,ix]=cir_metrics(clean,507,520,512)[0].reshape(len(ix),32,13)
            for name in cfg['noise_banks']:""")
assert 'measured=observe' in code
ns=dict(__file__=str(source/'prepare.py'),__name__='audit_replay',audit_out=out)
exec(compile(code,'CSI_audit_replay','exec'),ns)
import inspect
parser=inspect.getsource(ns['samples'].__globals__['parse'])
print(parser,flush=True)
assert 'pos-tachy' not in parser
ns['main']()
old=source/'run01/inputs'
a=np.load(out/'H.npy',mmap_mode='r')
b=np.load(old/'H.npy',mmap_mode='r')
checks={}
for j in range(len(a)):
    checks[f'view_{j}']=dict(max_abs=float(np.abs(a[j]-b[j]).max()),equal=bool(np.array_equal(a[j],b[j])))
    print(j,checks[f'view_{j}'],flush=True)
with np.load(out/'paired.npz') as rec,np.load(old/'paired.npz') as ref:
    for key in ('q','w','group','ap_levels','timestamp_s','file_number','raw_index','train','validation','original_train','test'):
        a,b=rec[key],ref[key]
        checks[key]=dict(equal=bool(np.array_equal(a,b)),different=int(np.count_nonzero(a!=b)),shape=list(a.shape))
        if key=='q':
            checks[key]['max_abs']=float(abs(a-b).max())
            checks[key]['clean_difference_max']=float(abs(a[0]-b[0]).max())
    (folder/'csi_replay.json').write_text(json.dumps(dict(checks=checks,parser=parser,
                original_prepare_sha256=hashlib.sha256(src.encode()).hexdigest()),indent=2))
    print('Complete',checks['q'],checks['w'],flush=True)
