"""Publish empirical errors without fitting any model or coordinate transform."""
from setup import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr
figs=out/'figures'
figs.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
    'axes.titlelocation':'left','axes.edgecolor':'#b4bdc3','text.color':'#16324c','xtick.color':'#334963','ytick.color':'#334963','axes.labelcolor':'#263d57',
    'figure.constrained_layout.use':True})
def save(fig,name):
    fig.savefig(figs/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)
data=loadz(out/'evaluation.npz')
xyz=data['xy'];ref=data['truth'];err=data['error']
N=len(ref);ff=data['file_number']
mask=data['quality'];cap=mask.sum(1)
idx=data['raw_index']
near=data['distance']
methods=data['method']
layers=['D2','Geometry-only','S7-C3','Classical AoA','P2','S7-B3','S7-C2']
nets=layers[:5]
palette=dict(zip(layers,['#006852','#3779b4','#cd7721','#7c51a2','#d2394f','#0c8195','#9b6243']))
views={'cf05':ff==5,'cf06':ff==6,'combined':ff>0}
assert len(set(zip(ff,idx)))==N and np.max(abs(np.linalg.norm(xyz-ref,axis=2)-err))<1e-9
trials=records(out/'per_seed.csv')
folds=records(out/'summary.csv')
assert len(trials)==120 and len(folds)==21
runs={m:np.where(methods==m)[0] for m in layers}
def tag(m):
    if m=='S7-C3':return 'S7-C3 (locked)'
    if m=='S7-B3':return 'S7-B3 (measured)'
    return m
def legend(fig,order,ncol):
    fig.legend([Line2D([0],[0],color=palette[m],lw=2.9) for m in order],[tag(m) for m in order],loc='outside lower center',
               ncol=ncol,fontsize=9,frameon=False)
def errors(m,keep):
    return err[runs[m]][:,keep]
def make_cdf(methods,suffix):
    fig,axs=plt.subplots(2,3,figsize=(14.1,7.3))
    for col,(loc,keep) in enumerate(views.items()):
        for k,ax in enumerate(axs[:,col]):
            x=np.linspace(0,3 if not k else 13,751)
            for m in methods[::-1]:
                E=np.array([np.searchsorted(np.sort(r),x,side='right')/len(r) for r in errors(m,keep)])
                ax.plot(x,E.mean(0),color=palette[m],lw=2.1 if m=='D2' else 1.65)
                if len(E)>1:ax.fill_between(x,E.min(0),E.max(0),color=palette[m],alpha=.08)
            ax.set(xlim=(0,x[-1]),ylim=((.75,1.007) if k else (0,1.018)),xlabel='Absolute position error (m)')
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(alpha=.24)
            ax.set_title(('Both files' if loc=='combined' else loc)+'   /   '+format(int(keep.sum()),',')+' records' if not k else 'Upper tail   /   '+loc,fontsize=11)
            if not col:ax.set_ylabel('Cumulative fraction')
            ax.axhline(.95,ls='--',lw=.85,color='#677078',alpha=.8)
    legend(fig,methods,min(5,len(methods)))
    save(fig,suffix)
make_cdf(nets,'cdf')
make_cdf(layers,'cdf_all')
exact=[];cdf=[]
for loc,take in views.items():
    rows=[]
    for m in layers:
        a=errors(m,take)
        for r,j in zip(a,runs[m]):
            e=np.sort(r)
            name=m+'_'+data['seed'][j]
            for k,v in enumerate(e):
                if k==len(rows):rows.append(dict(rank=k+1,cdf=(k+1)/len(e)))
                rows[k][name]=float(v)
        for z in np.arange(0,20.001,.01):
            fr=(a<=z).mean(1)
            cdf.append(dict(file=loc,method=m,threshold_m=round(float(z),2),fraction=fr.mean(),low=fr.min(),high=fr.max()))
    table('cdf_'+loc,rows)
table('cdf_grid',cdf)
colors=['#146885','#e38a20']
fig,aa=plt.subplots(2,4,figsize=(15,7.7))
sampler=['P2','Geometry-only','D2','S7-C3','S7-C2','S7-B3','Classical AoA']
for j,(ax,role) in enumerate(zip(aa.flat,['Reference']+sampler)):
    if j:
        pos=xyz[runs[role][0]]
        name=tag(role)+f"   ·   {err[runs[role][0]].mean():.3f} m"
    else:pos=ref;name='UE location in chart frame'
    ax.set_title(name,fontsize=10)
    for color,f in zip(colors,[5,6]):
        ax.scatter(*pos[ff==f].T,s=2.2,color=color,lw=0,alpha=.45)
    ax.set(xlim=(-20,6),ylim=(-21,5),aspect='equal')
    if j%4==0:ax.set_ylabel('y (m)')
    if j>=4:ax.set_xlabel('x (m)')
fig.suptitle('Frozen charts    /    seed 10   ·   blue cf05, amber cf06   ·   no output alignment',size=13)
save(fig,'charts')
fig,aa=plt.subplots(2,5,figsize=(15.5,6.1))
for j,(ax,run) in enumerate(zip(aa.flat,runs['P2'])):
    xy=xyz[run]
    record=next(r for r in trials if r['file']=='combined' and r['seed']==str(10+j) and r['method']=='P2')
    ax.set_title(f"{10+j}   /   {err[run].mean():.2f} m   /   {record['orientation']}",fontsize=9)
    ax.scatter(*xy.T,c=ref[:,0],s=1,alpha=.7,linewidth=0,cmap='viridis')
    ax.set(xlim=(-20,6),ylim=(-21,5),aspect='equal')
fig.suptitle('P2   /   Combined test    ·   color follows reference x   ·   untouched XY')
save(fig,'P2')
fig,aa=plt.subplots(1,3,figsize=(13.7,4.55))
for ax,(loc,take) in zip(aa,views.items()):
    dist=near[take]*100
    a=np.sort(dist)
    ax.plot(a,np.arange(1,len(a)+1)/len(a),lw=2,color='#006852')
    ax.axvline(np.median(a),color='#007962',ls=':')
    ax.axvline(10,color='#c1742f',ls='--')
    ax.set(xlim=(0,29),ylim=(0,1.015),xlabel='Nearest training point in XY (cm)')
    ax.set_title(f"{loc}   /   median {np.median(a):.2f} cm")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=.2)
save(fig,'nearest_distance')
fig,axs=plt.subplots(2,2,figsize=(12.8,7.5))
edges=[0,.025,.05,.1,.15,.25,np.inf]
quality=slice(None)

for ax,bins,name in zip(axs.flat,[[(near>=a)&(near<b) for a,b in zip(edges,edges[1:])],[cap==k for k in range(5)],
                 [(data['R_pair'].mean(1)>=a)&(data['R_pair'].mean(1)<b) for a,b in [(0,.6),(.6,.8),(.8,.9),(.9,1.1)]],
                 [(data['R_sub'].mean(1)>=a)&(data['R_sub'].mean(1)<b) for a,b in [(0,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.01)]]],
              ['Nearest training record (cm)','Qualified APs (Q1)','Mean R-pair','Mean R-sub']):
    labs={'Nearest training record (cm)':['<2.5','2.5-5','5-10','10-15','15-25','25+'],'Qualified APs (Q1)':list('01234'),
        'Mean R-pair':['<.6','.6-.8','.8-.9','.9+'],'Mean R-sub':['<.7','.7-.8','.8-.9','.9-.95','.95+']}[name]
    for method in ('D2','S7-C3','S7-B3','Geometry-only'):
        v=[errors(method,k).mean() if k.any() else np.nan for k in bins]
        ax.plot(range(len(v)),v,'o-',ms=5,lw=2,c=palette[method])
    ax.set_title(name,fontsize=10)
    ax.set(xticks=range(len(labs)),xticklabels=[f'{s}\nn={int(q.sum())}' for s,q in zip(labs,bins)],ylabel='MDE (m)',ylim=(0,ax.get_ylim()[1]*1.04))
    ax.grid(alpha=.24)
legend(fig,['D2','S7-C3','S7-B3','Geometry-only'],4)
save(fig,'groups')
fig,aa=plt.subplots(1,3,figsize=(13.5,4.15))
for ax,(loc,take) in zip(aa,views.items()):
    x=np.arange(5)
    for g,field,color in zip(['Q1','Uniform','Adaptive-Floor'],[mask,data['local_mask'],data['adaptive_mask']],['#155879','#d87d12','#9171ac']):
        vals=np.bincount(field[take].sum(1),minlength=5)/int(take.sum())
        ax.plot(x,vals,'o-',color=color,label=g,lw=2,ms=6)
    ax.set_title(loc)
    ax.set(xticks=x,xlabel='Passed AP count',ylim=(0,.56))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=.2)
aa[0].set_ylabel('Fraction of retained records')
fig.legend(*aa[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='outside lower center')
save(fig,'coverage')
fig,aa=plt.subplots(2,2,figsize=(9,7.8))
for j,ax in enumerate(aa.flat):
    ax.scatter(data['q_ref'][:,j],data['q_ap'][:,j],color='#9fb0c3',lw=0,s=2,alpha=.32)
    h=mask[:,j]
    ax.scatter(data['q_ref'][h,j],data['q_ap'][h,j],color='#007962',lw=0,s=3,alpha=.5)
    ax.plot([-1,1],[-1,1],lw=1,ls='--',c='#394a56')
    ax.set(xlim=(-1.03,1.03),ylim=(-1.03,1.03),aspect='equal',xlabel='Geometry cosine',ylabel='M2 cosine')
    ax.set_title('AP '+'ABCD'[j]+f'   /   {h.sum():,} qualified',fontsize=11)
fig.suptitle('Horizontal observations    ·    both files    ·    green passes Q1',fontsize=13)
save(fig,'angles')
fig,aa=plt.subplots(2,3,figsize=(13,7.6))
for j,(loc,take) in enumerate(list(views.items())[:2]):
    for k,name in enumerate(['Reference','D2','S7-C3']):
        a=aa[j,k]
        ok=take
        if not k:
            train=part()['original_train']
            positions=np.load(prepared/'UE_pos.npy')[train,:2]
            a.scatter(*positions.T,color='#c6d0d8',s=4,lw=0,alpha=.3)
            color=near[ok]*100
        else:color=errors(name,ok).mean(0)
        im=a.scatter(*ref[ok].T,c=color,s=5,lw=0,cmap='magma_r',vmin=0,vmax=[15,1.5,1.5][k])
        a.set(aspect='equal',xlim=(-16,4),ylim=(-18,2),xlabel='x (m)',ylabel='y (m)')
        a.set_title(loc+' / '+['nearest to training (cm)','D2 error (m)','S7-C3 error (m)'][k],fontsize=11)
        fig.colorbar(im,ax=a,shrink=.76,extend='max')
save(fig,'spatial')
print('Plotted and verified',len(trials),len(cdf))
