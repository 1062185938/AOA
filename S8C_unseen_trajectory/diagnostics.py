"""Post-freeze, evaluation only."""
from evaluate_new import *
from scipy.stats import spearmanr
import hashlib
d=l['distance']
ix=np.lexsort((s['raw_index'],s['file_number']))
np.testing.assert_array_equal(s['raw_index'][ix][:4345],np.arange(0,21722,5))
np.testing.assert_array_equal(s['raw_index'][ix][4345:],np.arange(3,13646,5))
assert len(set(zip(s['file_number'],s['raw_index'])))==N
assert read(out/'classical_check.json')['max_gap']==0
hist=loadz(old/'predictions.npz')
assert np.array_equal(hist['index'],part()['test'])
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
drift=[];strata=[];subgroup=[];related=[];pairs=[];solves=[];sanity=[]
def select(name):
    return np.flatnonzero(p['method']==name)
def xy_error(name,take):
    return err[select(name)][:,take]
for tag,valid in subset.items():
    for orient in ['same','mirror']:
        rows=records(out/'per_seed.csv')
        ii=[j for j in select('P2') if next(r for r in rows if r['file']==tag and r['method']=='P2' and r['seed']==p['seed'][j])['orientation']==orient]
        if ii:subgroup.append(dict(file=tag,orientation=orient,seeds=','.join(p['seed'][ii]),runs=len(ii),MDE=err[ii][:,valid].mean(),P95=np.percentile(err[ii][:,valid],95,axis=1).mean()))
    for name in traj:
        if name in ('D2','Geometry-only','P2','Classical AoA'):
            u=hist['error'][hist['method']==name].mean(1)
            v=xy_error(name,valid).mean(1)
            assert len(u)==len(v)
            drift.append(dict(file=tag,method=name,old=u.mean(),new=v.mean(),delta=v.mean()-u.mean(),pct=100*(v.mean()/u.mean()-1)))
        if name not in ('D2','Classical AoA'):
            for j in select(name)[:3]:
                jj=next(k for k in select('D2') if p['seed'][k]==p['seed'][j])
                pairs.append(dict(file=tag,seed=p['seed'][j],reference=name,MDE=err[j,valid].mean(),D2=err[jj,valid].mean(),gain=(err[j,valid]-err[jj,valid]).mean()))
        for k,v in [('distance',d),('APs',counts),('angle_deg',angle.mean(1)),('R_sub',s['r_sub'].mean(1)),('R_pair',s['r_pair'].mean(1)),('best_Q1',grade)]:
            vals=[float(spearmanr(v[valid],ee[valid]).statistic) for ee in err[select(name)]]
            related.append(dict(file=tag,method=name,field=k,rho=np.mean(vals),seed_sd=np.std(vals,ddof=1) if len(vals)>1 else ''))
    for label,field,take in [('Q1_2plus',p['strict'],valid&(counts>=2)),('unfiltered',p['full'],valid),('fallback',p['xy'][-1],valid)]:
        solves.append(dict(file=tag,rule=label,n=int(take.sum()),coverage=take.sum()/valid.sum(),**stats(np.linalg.norm(field[take]-y[take],axis=-1))))
    for label,gate in [('Q1',good),('Uniform',s['local_gate']),('Adaptive-Floor',adaptive)]:
        for j in range(4):
            ix=valid&gate[:,j]
            q=meas[ix,j];v=directions[ix,j]
            sanity.append(dict(file=tag,rule=label,ap='ABCD'[j],used=len(v),fraction=float(ix.sum()/valid.sum()),MAE=abs(q-v).mean(),wrong_sign_MAE=abs(q+v).mean(),rho=np.corrcoef(q,v)[0,1]))
    cuts=[0,.025,.05,.10,.15,.25,np.inf]
    bins={f'D{k}':(d>=a)&(d<b) for k,(a,b) in enumerate(zip(cuts,cuts[1:]))}
    bins.update({f'D{k}_ap{j}':keep&(counts==j) for k,keep in enumerate(list(bins.values())) for j in range(5)})
    for name,v,edges in [('score',grade,[0,.8,.9,.95,1.01]),('pair',s['r_pair'].mean(1),[0,.6,.8,.9,1.1]),('sub',s['r_sub'].mean(1),[0,.7,.8,.9,.95,1.01]),
           ('ang',angle.mean(1),[0,5,10,20,40,200])]:
        for a,b in zip(edges,edges[1:]):bins[f'{name}_{a}']=(v>=a)&(v<b)
    for k,take in bins.items():
        ix=take&valid
        if not ix.any():continue
        for name in traj:
            a=xy_error(name,ix)
            strata.append(dict(file=tag,group=k,method=name,n=int(ix.sum()),qualified=counts[ix].mean(),median_distance_m=np.median(d[ix]),
                 direction_angle_deg=angle[ix].mean(),MDE=float(a.mean()),MDE_sd=a.mean(1).std(ddof=1) if len(a)>1 else '',P95=np.percentile(a,95,axis=1).mean(),within1=(a<1).mean()))
for key,rows in [('fine_bins',strata),('correlations',related),('paired',pairs),('direct',solves),('mirrors',subgroup),('vs_original',drift),('axes_check',sanity)]:table(key,rows)
cols=['file','raw_index','filtered_index','timestamp_s','x','y','nearest_id','distance_m','nearest_time_s','interpolation_s','qualified','uniform','adaptive','mean_angle_deg','mean_sub','mean_pair','median_snr','fallback']
for a in 'ABCD':
    cols+=[a+'_'+k for k in ('estimated_q','true_q','sub','pair','snr','gate','angle_deg','abs_q_error')]
with open(out/'records.csv','w') as f:
    w=csv.writer(f);w.writerow(cols)
    for i in range(N):
        r=[int(files[i]),s['raw_index'][i],s['kept_index'][i],s['time_s'][i],*y[i],l['neighbor'][i],d[i],l['nearest_time'][i],l['interp_age'][i],
            counts[i],s['local_gate'][i].sum(),adaptive[i].sum(),angle[i].mean(),s['r_sub'][i].mean(),s['r_pair'][i].mean(),np.median(s['snr'][i]),int(counts[i]<2)]
        for j in range(4):r+=[meas[i,j],directions[i,j],s['r_sub'][i,j],s['r_pair'][i,j],s['snr'][i,j],int(good[i,j]),angle[i,j],dq[i,j]]
        w.writerow(r)
print('Diagnostics complete')
