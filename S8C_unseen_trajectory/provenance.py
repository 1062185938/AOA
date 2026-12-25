"""Confirm held-out keys, calibration and feature independence. No fitting."""
from setup import *
import re
t=part()
s=loadz(out/'features.npz'); pp=loadz(out/'predictions.npz')
assert read(out/'freeze.json')['sha256']==sha(out/'predictions.npz')
official_assignments=np.asarray([[6,2,16,18],[28,5,10,14],[24,8,22,15],[30,26,21,25],[3,7,1,12],[0,13,31,29],[20,11,9,27],[19,4,23,17]]).reshape(4,2,4)
from_dataset=np.array([[[2.6747,-13.8973,1.5601],[-0.45,0.8925,0.0323]],[[-11.2503,-9.689,1.5336],[0.7958,0.6053,0.0184]],[[-1.5314,-15.0595,1.5772],[0.2111,0.9773,0.0169]],[[-12.6844,-4.4833,1.7898],[0.9937,-0.0848,0.0734]]])
np.testing.assert_array_equal(official_assignments,rawmap)
native=read(raw/'spec.json')
lineage=[];reports=[]
published='https://dichasus.github.io/datasets/data/dichasus-cf0x/'
for f in range(2,7):
    a=read(offset(f))
    assert len(a['cpo'])==32 and len(a['sto'])==32
    log=dict(file=f,source=offset(f).name,sha256=sha(offset(f)),cpo_min=float(min(a['cpo'])),cpo_max=float(max(a['cpo'])),sto_min=float(min(a['sto'])),sto_max=float(max(a['sto'])),distribution='',public_sha256='',exact='',max_cpo='',max_sto='')
    if f in [5,6]:
        pub=here/f'cf{f:02d}_published.json'
        c=read(pub);assert c==a
        assert sha(pub)==sha(offset(f))
        log.update(distribution=published+offset(f).name,public_sha256=sha(pub),exact=True,max_cpo=float(np.max(abs(np.array(c['cpo'])-a['cpo']))),max_sto=float(np.max(abs(np.array(c['sto'])-a['sto']))))
    reports.append(log)
table('calibration_sources',reports)
aprows=[]
for j,ant in enumerate(geo['aps']):
    np.testing.assert_allclose(from_dataset[j],[ant['center_m'],ant['front']],atol=1e-6,rtol=0)
    r=np.array(ant['right']);u=np.array(ant['up']);n=np.array(ant['front'])
    assert np.dot(np.cross(u/np.linalg.norm(u),n/np.linalg.norm(n)),r/np.linalg.norm(r))>.999
    assert abs(ant['spacing_m'][0]-.118)<1e-7 and abs(ant['spacing_m'][1]-.118)<1e-7
    for (row,col),channel in np.ndenumerate(rawmap[j]):
        loc=np.array(ant['element_xyz_m'])[row,col]
        repro=np.array(ant['center_m'])+(col-1.5)*.118*r/np.linalg.norm(r)+(.5-row)*.118*u/np.linalg.norm(u)
        np.testing.assert_allclose(repro,loc,atol=1e-6)
        aprows.append(dict(ap='ABCD'[j],row=row,column=col,channel=int(channel),X=loc[0],Y=loc[1],Z=loc[2],chart_x=(loc[:2]@rotation)[0],chart_y=(loc[:2]@rotation)[1]))
table('channels',aprows)
allmeta=loadz(stage('S1')/'run01/all_records_metadata.npz')
assert set(allmeta['file_number'])=={2,3,4}
assert np.intersect1d(s['time_s'],allmeta['timestamp_s']).size==0
for name in ['train','validation','original_train','test']:
    ix=t[name]
    for file in range(2,7):
        lineage.append(dict(source='original_stride5',partition=name,file=file,N=int(sum(t['file_number'][ix]==file))))
for file in range(2,7):
    lineage.append(dict(source='new',partition='external_test',file=file,N=int(sum(s['file_number']==file))))
table('lineage',lineage)
def hashes(x):
    return {hashlib.sha256(np.ascontiguousarray(it)).digest() for it in x}
for view,actual,target in [('Global',s['global_cir'],np.load(prepared/'H.npy',mmap_mode='r')),('Local',s['local'],np.load(C/'run01/inputs/H.npy',mmap_mode='r')[0])]:
    h=hashes(actual);assert len(h)==7074 and not h.intersection(hashes(target))
    assert not hashes(abs(actual)).intersection(hashes(abs(target)))
    print('Full feature overlap',view,'0',flush=True)
checks=records(out/'verification.csv')
assert len(checks)==39
for line in checks:
    loc=root/line['folder']
    assert sha(loc/'model.pth')==line['sha256']
    assert not re.search(r'cf0[56]',(loc/'train_status.json').read_text())
    reference=read(B/f"run01/formal/B1-cos-Q1-h5-v0/seed{line['seed']}/train_status.json")
    assert reference['epoch1_triplets_sha256']==line['first_triplets']
for path in (C/'run01/inputs/paired.npz',B/'run01/split_indices.npz',stage('S6C')/'run01/split_indices.npz',
        stage('S7B3')/'run01/split_indices.npz',stage('S7B2')/'run01/homogeneous/split_indices.npz',D/'run01/split_indices.npz'):
    with np.load(path) as u:
        for k in ['file_number','raw_index','timestamp_s','train','validation','test','original_train']:
            if k in u:np.testing.assert_array_equal(u[k],t[k])
provenance=[]
for kn in ['S1','S3','S4','S5A','S5B','S5D','S6C','S7B2','S7B3','S7C1','S8B']:
    d=stage(kn)
    for path in sorted([*d.glob('*.py'),*d.glob('config.json'),*d.glob('run01/*split*indices.npz'),*d.glob('run01/*plan*.json'),*d.glob('run01/*selection.json')]):
        provenance.append(dict(file=str(path.relative_to(root)),sha256=sha(path),explicit_cf05_cf06=','.join(re.findall(r'(?i)cf0[56]',path.read_text(errors='ignore'))) if path.suffix!='.npz' else ''))
table('provenance',provenance)
write('lineage_check',dict(original_metadata=len(allmeta['file_number']),old_files=[2,3,4],new_files=[5,6],test_records=len(s['time_s']),old_records=len(t['test'])+len(t['original_train']),
    time_overlap=0,legacy_taps_overlap=0,local_taps_overlap=0,original_test_used_for_training=False,old_file_latest=float(allmeta['timestamp_s'].max()),new_file_earliest=float(s['time_s'].min()),
    new_timestamp_duplicates=int(len(s['time_s'])-len(set(s['time_s']))),archived_feature_blocks='cf02 cf03 cf04 only',all_frozen_hashes_verified=True,weight_count=len(checks),
    raw_directory=str(raw),requested_directory_exists=requested.exists(),cf06_first=int(s['raw_index'][s['file_number']==6].min()),ap_rotated=np.max(abs(np.load(prepared/'AP_pos.npy')[:,:2]-np.array([a['center_m'][:2] for a in geo['aps']])@rotation)).item()))
print('Verified file-disjoint history, all 64 new CPO/STO pairs, all 32 channel keys and all checkpoints.')
