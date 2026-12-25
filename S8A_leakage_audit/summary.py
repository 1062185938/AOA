from audit import *
from collections import Counter
res={}
for label in ('scan','formal'):
    stats=[z for z in rows(out/'sampler.csv') if z['stage']==label]
    res[label]={k:sum(int(z[k]) for z in stats) for k in ('total','anchor_out','pos_out','neg_out','positive_eq_negative','within_5s_negative','refs','matches')}
    assert res[label]['refs']==res[label]['matches']
pred=rows(out/'all_predictions.csv')
assert all(i['part'] in ['validation','test'] and i['finite']=='True' for i in pred)
res['archives']=dict(Counter(i['part'] for i in pred))
score=rows(out/'coverage.csv')
res['groups']=len(score)
res['max_score_diff']=[max(abs(float(row[k])) for row in score) for k in ['delta_mde','delta_p95']]
res['no_ap']={k:int(i['no_ap']) for i in score for k in [i['level']]}
res['mean_no_ap']={k:np.mean([float(r['no_ap_mde']) for r in score if r['level']==k]) for k in res['no_ap']}
res['fixed']=len(rows(out/'invariance.csv'))
assert all(row['exact']=='True' for row in rows(out/'invariance.csv'))
assert all(r['equal'] for r in s.read_json(out/'csi_replay.json')['checks'].values())
# Same acquisition source and time across splits, and exact horizontal co-location.
pts=np.load(Path(cfg['data_dir'])/'UE_pos.npy')
ref=v['original_train']
ids=v['test']
res['same_xy64']=len(set(map(tuple,pts[ref,:2])) & set(map(tuple,pts[ids,:2])))
res['same_xyz64']=len(set(map(tuple,pts[ref])) & set(map(tuple,pts[ids])))
res['timestamps_monotone']=bool(np.all(np.diff(v['timestamp_s'][ref])>0))
res['augmented_unique']={}
h=np.load(cr/'inputs/H.npy',mmap_mode='r')
slots={}
for i,key in enumerate(['train','validation','test']):
    for j in ([0,1,2,3,4,5,6,7,8,9,10] if i==0 else [0,1,2,3,4,5,12 if i==1 else 11]):
        for k in v[key]:
            key0=digest(h[j,k])
            if key0 in slots:
                raise RuntimeError((i,j,k,slots[key0]))
            slots[key0]=(i,j,k)
res['augmented_unique']['scan_actual_views']=len(slots)
del slots
# Count same-file time issues on the validation diagnostics as well.
a,p,n=v['validation_triplets'].T
res['validation']=dict(total=len(a),bad=int(np.sum(~np.isin(v['validation_triplets'],v['validation']))),
     neg_equal_pos=int(sum(n==p)),neg_5s=int((abs(v['timestamp_s'][a]-v['timestamp_s'][n])<=5).sum()))
# All S7C1 formal outputs with each gate size, including zero.
apmask=np.load(out/'independent_mask.npy')
items=[]
raw=pts[ids,:2].astype('f')
for row in rows(cr/'formal_final.csv'):
    chart=np.load(row['chart'])
    err=np.linalg.norm(chart['xy']-raw,axis=-1)
    for j,level in enumerate(chart['views']):
        nap=(v['w'][j] if j<6 else apmask)[ids].sum(axis=1)
        for i in range(5):
            vals=err[j,nap==i]
            items.append(dict(method=row['method'],seed=row['seed'],level=level,aps=i,n=len(vals),
                           MDE=float(vals.mean()) if len(vals) else '',P95=float(np.percentile(vals,95)) if len(vals) else ''))
table('coverage_by_ap',items)
write('summary',res)
print(res)
