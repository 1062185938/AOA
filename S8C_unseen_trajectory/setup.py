from pathlib import Path
import os,sys,json,numpy as np,csv,hashlib
here=Path(__file__).resolve().parent
root=here.parent
out=here/'run01'
out.mkdir(exist_ok=True)
def stage(k):return next(root.glob(k+'_*'))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(key,ob):
    f=out/(key+'.json')
    temp=f.with_suffix('.partial')
    temp.write_text(json.dumps(ob,ensure_ascii=False,indent=2,allow_nan=False))
    temp.replace(f)
def table(key,rows):
    assert rows
    with open(out/(key+'.csv'),'w') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def records(p):
    with open(p) as s:return list(csv.DictReader(s))
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as g:
        for block in iter(lambda:g.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
A=stage('S5A');B=stage('S5B');C=stage('S7C1');D=stage('S5D')
old=stage('S8B')/'run01'
legacy=stage('S8C') if not here.name.startswith('S8C') else next(f for f in root.glob('S8C_*') if f!=here)
cfg=read(B/'config.json')
s5a=read(A/'config.json')
requested=Path('/mnt/sda2/mydata/CSI_dat')
raw=requested if requested.is_dir() else Path(s5a['raw_dir'])
source=lambda f:raw/f'dichasus-cf{f:02d}.tfrecords'
offset=lambda f:raw/f'reftx-offsets-dichasus-cf{f:02d}.json'
prepared=Path(cfg['data_dir'])
rotation=np.array(read(A/'run01/alignment.json')['legacy_rotation'])
geo=read_json=read(A/'geometry_s1_snapshot.json')
rawmap=np.array([a['channels'] for a in geo['aps']])
def loadz(f):
    with np.load(f,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def part():
    original=loadz(old/'split_indices.npz')
    return original
def models():
    res=[]
    for m,t,folder in [('P2','Global',B/'run01/formal/P2-none-Q0-h0-v0'),('Geometry-only','Global',old/'Geometry-only'),
            ('D2','Global',B/'run01/formal/B1-cos-Q1-h5-v0'),('S7-C3','Local',C/'run01/formal/C3_0.1'),
            ('S7-C2','Local',C/'run01/formal/C2_0.1')]:
        for seed in range(10,13 if m.startswith('S7') else 20):
            loc=folder/f'seed{seed}'
            res.append((m,seed,t,loc))
    return res
if __name__=='__main__':
    assert not (out/'predictions.npz').exists()
    assert all(source(j).exists() and offset(j).exists() for j in [2,3,4,5,6])
    r=part()
    assert set(r['file_number'])=={2,3,4}
    assert not np.intersect1d(r['test'],r['original_train']).size
    ref=np.array([16681,13345,3336,2669])
    np.testing.assert_equal(ref,[len(r[k]) for k in ('file_number','original_train','test','validation')])
    for file in [C/'run01/split_indices.npz',B/'run01/split_indices.npz',C/'run01/inputs/paired.npz',stage('S6C')/'run01/split_indices.npz']:
        with np.load(file) as dd:
            for k in ('file_number','raw_index','timestamp_s','test','original_train','validation','train'):
                if k in dd:np.testing.assert_array_equal(dd[k],r[k])
    with np.load(A/'run01/observations.npz') as z:
        for k in ['file_number','raw_index','timestamp_s']:np.testing.assert_array_equal(r[k],z[k])
    np.testing.assert_array_equal(np.load(prepared/'timestamps.npy'),r['timestamp_s'])
    spec=read(raw/'spec.json')
    np.testing.assert_array_equal(rawmap,np.array([k['assignments'] for k in spec['antennas']]))
    np.testing.assert_array_equal(np.sort(rawmap.ravel()),np.arange(32))
    ca=np.array([k['location'] for k in spec['antennas']])
    np.testing.assert_allclose(ca[:,:2]@rotation,np.load(prepared/'AP_pos.npy')[:,:2],atol=1e-6)
    for a,b in zip(spec['antennas'],geo['aps']):
        for k,v in [('location','center_m'),('direction','front'),('rightvector','right'),('upvector','up')]:np.testing.assert_allclose(a[k],b[v])
        np.testing.assert_allclose(b['spacing_m'],[a['spacingX'],a['spacingY']])
    grid=records(C/'run01/validation_grid.csv')
    champ=min(grid,key=lambda t:(float(t['MDE']),float(t['P95'])))
    assert champ['method']=='C3' and float(champ['weight'])==.1
    frozen=read(C/'run01/selection.json')
    assert not frozen['test_used'] and frozen['weights']=={'C2':.1,'C3':.1}
    rows=[]
    for m,s,view,d in models():
        status=read(d/'train_status.json')
        assert status['epochs_completed']==100 and status['seed']==s
        assert not status['nonfinite'] and status['stage']=='formal'
        assert status['steps']==134
        assert status['epoch1_triplets_sha256']==read(B/f'run01/formal/B1-cos-Q1-h5-v0/seed{s}/train_status.json')['epoch1_triplets_sha256']
        rows.append(dict(method=m,seed=s,preprocess=view,folder=str(d.relative_to(root)),sha256=sha(d/'model.pth'),first_triplets=status['epoch1_triplets_sha256']))
    table('checkpoints',rows)
    table('selection',grid)
    calibrations=[]
    for f in range(2,7):
        a=read(offset(f))
        assert all(len(a[k])==32 and np.isfinite(a[k]).all() for k in ('cpo','sto'))
        for (j,h,w),i in np.ndenumerate(rawmap):
            ref=rawmap[j,0,0]
            calibrations.append(dict(file=f,ap='ABCD'[j],row=h,column=w,channel=i,reference=ref,cpo_rad=a['cpo'][i],sto_sample=a['sto'][i],
                local_cpo_rad=a['cpo'][i]-a['cpo'][ref],local_sto_sample=a['sto'][i]-a['sto'][ref]))
    table('offsets',calibrations)
    ids=np.array([sha(offset(f)) for f in range(2,7)])
    print('OFFSETS',ids,flush=True)
    write('lock',dict(holdout=[5,6],historical_files=[2,3,4],raw=str(raw),strategy='stride5 continued across the two test files; no new split, no fitting',
        historic={k:int(sum(r['file_number']==k)) for k in (2,3,4)},s7_primary=champ,selection=frozen,extra='C2 predeclared for measured reference',
        calibration_hashes=ids.tolist(),schema_hash=sha(raw/'spec.json'),stride=5,height=cfg['height_m'],rotation=rotation.tolist(),
        weights=len(rows),local_gate=read(C/'run01/inputs/complete.json')['threshold'],quality_gate=s5a['horizontal_gate']))
    print('Frozen',len(rows),champ,raw,flush=True)
