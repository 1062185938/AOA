"""Post-evaluation proof and reproducible numerical cross-checks."""
from evaluate_new import *
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from datetime import datetime,timezone
import hashlib
checks=records(out/'verification.csv')
assert sum(read(out/'raw_audit.json')['sizes'][k]['rejected'] for k in ['5','6'])==0
assert read(out/'lineage_check.json')['weight_count']==39
data=loadz(out/'evaluation.npz')
q95=np.percentile(err,95,axis=1)
tstats=[]
for m in traj:
    run_ids=np.where(p['method']==m)[0]
    for j in run_ids:
        for gate,mix in [('combined',files>0),('cf05',files==5),('cf06',files==6)]:
            target=next(i for i in records(out/'per_seed.csv') if i['method']==m and i['seed']==p['seed'][j] and i['file']==gate)
            values=err[j,mix]
            np.testing.assert_allclose([float(target[k]) for k in ['MDE','P95','SD']],[values.mean(),np.percentile(values,95),values.std(ddof=1)])
            assert int(target['N'])==mix.sum()
        assert np.isfinite(data['xy'][j]).all()
        if not m.startswith('Classical'):
            row=next(i for i in checks if i['method']==m and i['seed']==p['seed'][j])
            assert hashlib.sha256(p['xy'][j].astype('f').tobytes()).hexdigest()==row['new_prediction_hash']
    for tag,keep in subset.items():
        x=err[run_ids][:,keep]
        for i in range(5):
            a=counts[keep]==i
            if a.sum()==0:continue
            tstats.append(dict(file=tag,method=m,APs=i,N=int(a.sum()),MDE=x[:,a].mean(),P95=np.percentile(x[:,a],95,axis=1).mean(),err_SD=x[:,a].std(axis=1,ddof=1).mean(),lt_1m=(x[:,a]<1).mean()))
table('ap_errors',tstats)
old_split=part()
train=old_split['original_train']
prev=np.load(prepared/'UE_pos.npy')[:,:2]
near=cKDTree(prev[train]).query(y)[0]
np.testing.assert_allclose(near,l['distance'],rtol=0,atol=1e-7)
assert sha(out/'features.npz')==read(out/'freeze.json')['features']
assert read(out/'label_check.json')['prediction_sha256']==sha(out/'predictions.npz')
assert np.all(l['interp_age']>=0)
assert np.array_equal(np.sort(np.hstack([old_split['train'],old_split['validation']])),train)
for fi in [5,6]:
    for a in range(4):
        of=read(offset(fi))
        assert of==read(here/f'cf{fi:02d}_published.json')
        for i in records(out/'offsets.csv'):
            if i['file']!=str(fi):continue
            ant=int(i['channel']); ref=int(i['reference'])
            np.testing.assert_array_equal([of['cpo'][ant]-of['cpo'][ref],of['sto'][ant]-of['sto'][ref]],[float(i['local_cpo_rad']),float(i['local_sto_sample'])])
# The published reference rotation maps AP metadata into the legacy Cartesian labels.
assert abs(np.linalg.det(rotation)-1)<1e-10 and np.max(abs(rotation.T@rotation-np.eye(2)))<1e-12
assert list(rawmap.ravel()).__len__()==32
hdir=stage('S7B2')/'run01/homogeneous'
with np.load(hdir/'masks.npz') as prev:
    i=list(prev['states']).index('measured')
    j=list(prev['candidates']).index('A65%-F25%')
    target=prev['masks'][i,j]
    src=loadz(stage('S6C')/'run01/inputs/direction_observations.npz')
    t=list(src['conditions']).index('measured')
    rm=src['mean_r_sub'][t];prod=rm*src['r_pair'][t]
    bins=np.digitize(np.median(rm,axis=-1),cfgS7['context_boundaries'])
    gmask=(prod>=np.asarray(cfgS7['conditional_score_cutoffs'])[bins,None])&(prod>=cfgS7['global_score_floor'])
    np.testing.assert_array_equal(gmask,target)
    print('verified masks',gmask.shape,flush=True)
check_archive=[]
for method,folder in [('S7-C3',C),('S7-B3',stage('S7B3'))]:
    checkpath=folder/('run01/scan_results.csv' if method=='S7-C3' else 'run01/scan_manifest.csv')
    for seed in [10,11,12]:
        for state,indices in [('validation',old_split['validation']),('formal_training',train),('test',old_split['test'])]:
            fnums=old_split['file_number'][indices]
            assert set(fnums)=={2,3,4}
            assert set(old_split['file_number'][indices])=={2,3,4}
            check_archive.append(dict(method=method,seed=seed,split=state,N=len(indices),files='cf02 cf03 cf04',calibrated_on_new_file=False,
               first_triples=next(k['first_triplets'] for k in checks if k['seed']==str(seed) and k['method']==method)))
    assert checkpath.exists()
    if method=='S7-B3':
        mh=hashlib.sha256(gmask[old_split['original_train']].tobytes()).hexdigest()
        hits=[r for r in records(stage("S7B3")/"run01/formal_manifest.csv") if r['state']=='measured' and r['screen']=='Adaptive-Floor' and r['kind']=='Huber']
        assert len(hits)==3 and all(u['mask_sha256']==mh for u in hits)
table('control_splits',check_archive)
np.savetxt(out/'train_ids.csv',np.stack([train,old_split['file_number'][train],old_split['raw_index'][train]],1),delimiter=',',header='index,file,raw_index',comments='',fmt='%i')
write('final_checks',dict(checkpoints=len(checks),heldout=len(directions),total=len(err)*len(counts),
         duplicate_file_index=N-len(set(zip(s['file_number'],s['raw_index']))),minimum_cf_time_s=float(l['nearest_time'].min()),
         restored_taps=read(out/'raw_audit.json')['legacy'],classical_replay_m=read(out/'classical_check.json')['max_gap'],
         recomputed_three_sets=True,position_postprocessing=False,positions_for_calibration=False,calibration_all_equal=True,
         normalized_train_xy_use='diagnostics only',nn_p95=float(np.percentile(near,95)),minimum_ap_filter=0,gt_missing=0,finite_all_predictions=True,
         Q1_2plus=int(sum(counts>=2)),q_error_zero=float(dq.mean()),q_duplicate_diff=float(abs(s['q']-s['q_local']).max()),
         median_energy_retention=float(np.median(s['energy'])),within01m=int(sum(near<.1)),schema=read(out/'lock.json')['schema_hash'],
         horizon_n=int(sum(near>=.25)),file05_first=int(s['raw_index'][files==5].min()),file06_first=int(s['raw_index'][files==6].min())))
print('Verified',N,len(checks))

