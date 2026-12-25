"""Plots, paired diagnostics and quality checks. No model fitting or tuning."""
from experiment import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t
from scipy.spatial import cKDTree
figdir=out/'figures'
figdir.mkdir(exist_ok=True)
def rows(name):
    with open(out/(name+'.csv')) as f:return list(csv.DictReader(f))
saved=np.load(out/'predictions.npz')
xy=saved['xy']
err=saved['error']
y=saved['truth']
counts=saved['n_ap']
labels=saved['method']
ids=saved['index']
m=['B1','P2','Geometry-only','D2','D2-Shuffle','Classical AoA']
pal=['#737784','#bf7800','#4079b5','#007962','#ba4058','#69439d']
colors=dict(zip(m,pal))
obs=np.load(Path(cfg['s5a_dir'])/'run01/observations.npz')
split=np.load(out/'split_indices.npz')
assert np.array_equal(ids,split['test'])
assert len(ids)==len(set(ids))==3336
np.testing.assert_array_equal(np.linalg.norm(xy-y,axis=-1),err)
pairs=rows('per_seed')
for label in m:
    assert sum(labels==label)==(1 if label==m[-1] else 10)
    if label==m[-1]:continue
    for seed in seeds:
        ref=read_json(path('D2',seed)/'train_status.json')
        stat=read_json(path(label,seed)/'train_status.json')
        assert ref['epoch1_triplets_sha256']==stat['epoch1_triplets_sha256']
        assert all((path(label,seed)/file).exists() for file in ['model.pth','loss.csv','gradients.csv'])
def save(fig,name):
    fig.savefig(figdir/(name+'.png'),dpi=175,bbox_inches='tight',facecolor='white')
    plt.close(fig)
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#263946','text.color':'#182937','axes.spines.bottom':True,
    'axes.edgecolor':'#a3b0bc','figure.constrained_layout.use':True})
def draw_chart(ax,z,title,shared=True):
    ax.scatter(z[:,0],z[:,1],c=y[:,0],cmap='viridis',s=2.4,alpha=.74,linewidth=0,rasterized=True)
    ax.set_aspect('equal',adjustable='box')
    if shared:
        ax.set(xlim=(-20,9),ylim=(-22,6))
    ax.set_title(title,fontsize=10)
    ax.tick_params(axis='both',labelsize=8)
fig,axes=plt.subplots(2,4,figsize=(14.3,7.2))
draw_chart(axes.flat[0],y,'UE reference')
for i,name in enumerate(m):
    arr=xy[labels==name][0]
    draw_chart(axes.flat[1+i],arr,name+(' (free frame)' if i==0 else ''),i!=0)
ax=axes.flat[-1]
ax.bar(range(5),np.bincount(counts),color='#456475')
for j,n in enumerate(np.bincount(counts)):ax.text(j,n+33,str(n),ha='center',fontsize=9)
ax.set(xlabel='Qualified APs per record',ylabel='Test records',ylim=(0,1660))
ax.set_title('Q1 coverage',fontsize=10)
fig.suptitle('S8-B   |   Seed 10 and deterministic AoA   ·   color follows true x   ·   no alignment',fontsize=14)
save(fig,'charts')
for method in m[:-1]:
    fig,axes=plt.subplots(2,5,figsize=(15.2,6.4))
    values=xy[labels==method]
    for j,ax in enumerate(axes.flat):
        draw_chart(ax,values[j],f'Seed {seeds[j]}'+(f'   {err[labels==method][j].mean():.3f} m' if method!='B1' else ''),method!='B1')
    fig.suptitle(method+'   |   All 3,336 test records per seed, color follows reference x')
    save(fig,method)
fig,axs=plt.subplots(1,3,figsize=(14.8,4.15))
for k,ax in enumerate(axs):
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    for method in m[1:]:
        a=err[labels==method]
        if k==0:
            curves=np.sort(a,axis=1)
            ax.plot(curves.ravel() if len(a)==1 else np.sort(a.ravel()),np.arange(1,a.size+1)/a.size,color=colors[method],lw=2)
        elif k==1:
            ax.plot(np.arange(10,20),np.broadcast_to(a.mean(1),(10,)),'.-',color=colors[method],lw=1.5,ms=7)
        else:
            g=np.array([a[:,counts==p].mean(1) for p in range(5)])
            ax.plot(range(5),g.mean(1),'.-',color=colors[method],lw=1.7,ms=9)
    if k==0:ax.set(xlabel='Direct error (m)',ylabel='Fraction of test predictions',xlim=(0,5),ylim=(0,1.01))
    if k==1:ax.set(xlabel='Seed',ylabel='Mean distance error (m)',xticks=seeds)
    if k==2:ax.set(xlabel='Qualified AP count',ylabel='Mean distance error (m)',xticks=range(5))
    ax.set_title(['Test error CDF','Paired initialization','Coverage strata'][k])
fig.legend([Line2D([0],[0],color=colors[z],lw=3) for z in m[1:]],m[1:],loc='outside lower center',ncol=5,frameon=False)
save(fig,'position')
fig,axes=plt.subplots(1,3,figsize=(14,4.3))
for ax,key,title in zip(axes,['triplet','h','total'],['Triplet','Horizontal residual (unscaled)','Total objective']):
    for label in m[:-1]:
        if (key=='triplet' and label=='Geometry-only') or (key=='h' and label in ['B1','P2']):continue
        curve=np.array([float(r[key]) for r in rows('training_loss') if r['method']==label]).reshape(10,100)
        ax.plot(range(1,101),curve.mean(0),color=colors[label],lw=1.8)
        ax.fill_between(range(1,101),curve.min(0),curve.max(0),color=colors[label],alpha=.11)
    ax.set_yscale('log')
    ax.set_title(title)
    ax.grid(alpha=.22)
    ax.set_xlabel('Epoch')
fig.legend([Line2D([0],[0],color=colors[z],lw=3) for z in m[:-1]],m[:-1],loc='outside lower center',ncol=5,frameon=False)
save(fig,'losses')
# Include a paired diagnostic for the multi-AP-only direct solver and per-AP strata.
info=[]
for name in m[1:]:
    for group,valid in [('all',counts>=0),('weak',counts<2),('multi',counts>=2)]+[(str(i),counts==i) for i in range(5)]:
        d=err[labels==name][:,valid]
        stat=dict(method=name,subset=group,N=int(valid.sum()))
        for key,x in [('MDE',d.mean(1)),('P95',np.percentile(d,95,axis=1)),('fraction_1m',(d<1).mean(1))]:
            stat[key]=float(x.mean())
            stat[key+'_sd']=float(x.std(ddof=1)) if len(x)>1 else ''
        info.append(stat)
write_csv(out/'ap_summary.csv',info)
print('Verified',len(pairs),'outputs',len(info),'strata',flush=True)
