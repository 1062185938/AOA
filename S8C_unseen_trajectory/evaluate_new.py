"""Frozen evaluation. Rank metrics are exact, with 5% neighbors and dense distances in chunks."""
from setup import *
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
S=A
geo=read(S/'geometry_s1_snapshot.json')
rotation=np.asarray(read(S/'run01/alignment.json')['legacy_rotation'])
bounds=np.asarray(read(S/'run01/grid_definition.json')['grid_bounds_m'])
ap=np.array([a['center_m'] for a in geo['aps']])
axes=np.array([a['right'] for a in geo['aps']])
axes/=np.linalg.norm(axes,axis=1,keepdims=True)
assert sha(out/'predictions.npz')==read(out/'freeze.json')['sha256']==read(out/'label_check.json')['prediction_sha256']
l=loadz(out/'labels.npz')
s=loadz(out/'features.npz')
p=loadz(out/'predictions.npz')
for name in ['raw_index','file_number','time_s']:
    np.testing.assert_array_equal(s[name],l[name])
    np.testing.assert_array_equal(p[name],l[name])
y=l['xy']
files=p['file_number'];N=len(files)
meas=s['q'];good=s['gate'].astype(bool);counts=good.sum(1)
np.testing.assert_array_equal(np.array(list(read(out/'lock.json')['quality_gate'])),[.9,.8,10])
np.testing.assert_array_equal(good,(s['r_sub']>=.9)&(s['r_pair']>=.8)&(s['snr']>=10))
delta=l['xyz_native'][:,None,:]-ap
directions=(delta*axes).sum(-1)/np.linalg.norm(delta,axis=-1)
angle=np.degrees(np.abs(np.arcsin(np.clip(meas,-1,1))-np.arcsin(directions)))
dq=np.abs(directions-meas)
centers=ap[:,:2]@rotation
fixed=np.column_stack([y,np.broadcast_to(cfg['height_m'],N)])
cfgS7=read(stage('S7B2')/'run01/candidate_parameters.json')['A65%-F25%']
ctx=np.digitize(np.median(s['r_sub'],axis=-1),cfgS7['context_boundaries'])
sc=s['r_sub']*s['r_pair']
cut=np.array(cfgS7['conditional_score_cutoffs'])[ctx,None]
adaptive=(sc>=cut)&(sc>=cfgS7['global_score_floor'])
grade=np.max(np.where(good,sc,0),axis=1)
subset={'cf05':files==5,'cf06':files==6,'combined':files>0}
err=np.linalg.norm(p['xy'].astype('d')-y,axis=-1)
assert err.shape==(40,7074) and np.isfinite(err).all()
traj=np.array([*dict.fromkeys(p['method'])])
def stats(z):
    return dict(MDE=float(z.mean()),P95=float(np.percentile(z,95)),SD=float(z.std(ddof=1)),RMSE=float(np.sqrt(np.mean(z**2))),median=float(np.median(z)),lt_05=float(np.mean(z<.5)),lt_1=float(np.mean(z<1)),lt_2=float(np.mean(z<2)))
def view(method):
    if method.startswith('S7'):return 'Local'
    return 'Global'
def quality(group,mask=None):
    label={'Q1':good,'Uniform':s['local_gate'],'Adaptive-Floor':adaptive}
    return label[group].sum(1)
def do_structure(gt,yp):
    n=len(gt);k=int(.05*n)
    c=np.arange(n,dtype=np.int16)[None]
    ranks=np.empty((n,n),np.int16)
    near=np.empty((n,k),np.int16)
    def rank(y,i):
        d=cdist(y[i],y)
        d[np.arange(len(i)),i]=-1
        sorted_i=d.argsort(axis=1)
        r=np.empty(sorted_i.shape,np.int16)
        np.put_along_axis(r,sorted_i,c,axis=1)
        return d,r,sorted_i[:,1:k+1]
    for start in range(0,n,160):
        i=np.arange(start,min(start+160,n))
        _,r,w=rank(gt,i);ranks[i]=r;near[i]=w
    fac=2/(n*k*(2*n-3*k-1))
    for j,xx in enumerate(yp):
        tw=ct=0;dot=aa=bb=0.
        for start in range(0,n,160):
            i=np.arange(start,min(start+160,n))
            d,pr,pn=rank(xx,i)
            tw+=np.maximum(np.take_along_axis(ranks[i],pn,1)-k,0).sum()
            ct+=np.maximum(np.take_along_axis(pr,near[i],1)-k,0).sum()
            dist=cdist(gt[i],gt)
            d[np.arange(len(i)),i]=0
            aa+=np.einsum('ij,ij->',dist,dist)
            bb+=np.einsum('ij,ij->',d,d)
            dot+=np.einsum('ij,ij->',dist,d)
        ks=np.sqrt(max(0.,1.-dot**2/(aa*bb))) if bb else np.nan
        cov=(xx-xx.mean(0)).T@(gt-gt.mean(0))
        sv=np.linalg.svd(cov,compute_uv=False)
        reflected='undetermined' if sv[0]<=0 or sv[1]/sv[0]<1.e-8 else 'mirror' if np.linalg.det(cov)<0 else 'same'
        svx=np.linalg.svd(xx-xx.mean(0),compute_uv=False)/np.sqrt(n)
        yield dict(TW=1-fac*tw,CT=1-fac*ct,KS=ks,orientation=reflected,collapse=int(svx[0]<.25 or svx[1]/max(svx[0],1e-10)<.01))
def aggregate(rows,keys,metrics):
    from collections import defaultdict
    bucket=defaultdict(list)
    for r in rows:bucket[tuple(r[k] for k in keys)].append(r)
    outrows=[]
    for key,rr in bucket.items():
        b=dict(zip(keys,key))
        b.update(N=rr[0]['N'],runs=len(rr))
        for k in metrics:
            a=np.array([r[k] for r in rr])
            b[k]=float(a.mean());b[k+'_seed_sd']=float(a.std(ddof=1)) if len(rr)>1 else ''
        if 'orientation' in rr[0]:b.update(mirrors=sum(r['orientation']=='mirror' for r in rr),undetermined=sum(r['orientation']=='undetermined' for r in rr),collapsed=sum(r['collapse'] for r in rr))
        outrows.append(b)
    return outrows
per=[];bygroup=[];obs=[];cover=[];distr=[];scores=[];quality_bins=[]
ed=[('d0',0,.1),('d1',.1,.25),('d2',.25,.5),('d3',.5,1),('d4',1,2),('d5',2,float('inf'))]
levels={name:(l['distance']>=a)&(l['distance']<b) for name,a,b in ed}
levels.update({f'ap{i}':counts==i for i in range(5)})
levels.update({'multi':counts>=2,'weak':counts<2,'local_multi':s['local_gate'].sum(1)>=2,'adaptive_multi':adaptive.sum(1)>=2})
levels.update({'no_Q1':grade==0,'Q1_best_lt90':(grade>0)&(grade<.9),'Q1_best_90_95':(grade>=.9)&(grade<.95),'Q1_best_95_99':(grade>=.95)&(grade<.99),'Q1_best_ge99':grade>=.99})
levels.update({'low_phase':s['r_sub'].mean(1)<.8,'mid_phase':(s['r_sub'].mean(1)>=.8)&(s['r_sub'].mean(1)<.9),'high_phase':s['r_sub'].mean(1)>=.9})
def save_arrays():
    np.savez_compressed(out/'evaluation.npz',**p,truth=y,error=err,distance=l['distance'],nearest=l['neighbor'],time_gap=l['nearest_time'],q_ap=meas,quality=good,q_ref=directions,angular_deg=angle,
                  local_mask=s['local_gate'],adaptive_mask=adaptive,R_sub=s['r_sub'],R_pair=s['r_pair'],snr=s['snr'],CIR_energy=s['energy'],q_error=dq)
def audit():
    for tag,keep in subset.items():
        ds=l['distance'][keep];t=l['nearest_time'][keep]
        distr.append(dict(file=tag,N=len(ds),min_m=ds.min(),mean_m=ds.mean(),median_m=np.median(ds),P95_m=np.percentile(ds,95),max_m=ds.max(),frac_lt10cm=(ds<.1).mean(),
                    frac_lt1m=(ds<1).mean(),min_time_s=t.min(),median_time_s=np.median(t),median_z_m=float(np.median(l['xyz_native'][keep,2])),gt_age_p95=float(np.percentile(l['interp_age'][keep],95))))
        for qual in ['Q1','Uniform','Adaptive-Floor']:
            ct=quality(qual)[keep]
            cover.append(dict(file=tag,quality=qual,N=len(ct),AP_fraction=ct.mean()/4,records_ge1=(ct>=1).mean(),records_ge2=(ct>=2).mean(),
                       **{'ap_'+str(i):int(sum(ct==i)) for i in range(5)}))
        for code,gate in [('All',np.ones_like(good)),('Q1',good),('Uniform',s['local_gate']),('Adaptive-Floor',adaptive)]:
            for j in range(5):
                take=keep[:,None]&gate
                if j!=4:take=take&(np.arange(4)[None]==j)
                if not take.any():continue
                obs.append(dict(file=tag,gate=code,AP='ABCD*'[j],N=int(take.sum()),coverage=float(take.sum()/keep.sum()/(4 if j==4 else 1)),
                         R_sub=s['r_sub'][take].mean(),R_pair=s['r_pair'][take].mean(),median_snr=np.median(s['snr'][take]),q_MAE=dq[take].mean(),
                         q_P95=np.percentile(dq[take],95),angle_MAE_deg=angle[take].mean(),angle_P95_deg=np.percentile(angle[take],95),
                         gt_q_correlation=np.corrcoef(meas[take],directions[take])[0,1]))
        for label,sel in levels.items():
            if (keep&sel).any():
                for j in range(len(err)):
                    ix=sel&keep
                    bygroup.append(dict(file=tag,stratum=label,method=p['method'][j],seed=p['seed'][j],N=int(ix.sum()),**stats(err[j,ix])))
    table('coverage',cover)
    table('quality',obs)
    table('nearest',distr)
    table('strata_seed',bygroup)
    table('strata',aggregate(bygroup,['file','stratum','method'],list(stats(err[0]))))
    save_arrays()
    for tag,keep in subset.items():
        print('Start',tag,int(keep.sum()),flush=True)
        for j,st in enumerate(do_structure(y[keep],p['xy'][:,keep].astype('d'))):
            row=dict(file=tag,method=p['method'][j],seed=p['seed'][j],N=int(keep.sum()),**stats(err[j,keep]),**st)
            per.append(row)
            if j%5==0:print(tag,j,row['method'],row['MDE'],flush=True)
        table('per_seed',per)
    assert len(per)==120
    summary=aggregate(per,['file','method'],list(stats(err[0]))+['TW','CT','KS'])
    table('summary',summary)
    print('All scored',len(summary))
if __name__=='__main__':audit()
