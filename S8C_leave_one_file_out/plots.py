"""Plot fixed results. World coordinates for the trajectory display only."""
from experiment import *
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.edgecolor':'#b5c1ce','text.color':'#142534'})
def save(fig,key):
    fig.savefig(root/(key+'.png'),dpi=162,bbox_inches='tight')
    plt.close(fig)
z=np.load(root/'all_folds.npz')
ids=z['order']
truth=z['truth']
coords=z['xy']
n=z['ap_count']
hit=z['paired']
net=z['methods'].tolist()
f=np.load(root/'cf02/split_indices.npz')['file_number'][ids]
color=['#737784','#bf7800','#4079b5','#007962','#ba4058','#69439d']
error=np.linalg.norm(coords-truth,axis=-1)
assert np.isfinite(coords).all()
meta=list(csv.DictReader(open(root/'summary.csv')))
for i,m in enumerate(net):
    rec=next(r for r in meta if r['file']=='pooled' and r['method']==m and r['subset']=='all')
    assert abs(error[i].mean()-float(rec['MDE']))<1e-6
fig,ax=plt.subplots(1,3,figsize=(13.5,4.2),layout='constrained')
for j,(name,take) in enumerate([('All held-out records',n>=0),('At least two qualified APs',n>=2),('Fewer than two qualified APs',n<2)]):
    for i in [1,2,3,4,5]:
        x=np.sort(error[i][:,take].ravel())
        ax[j].plot(x,np.arange(1,len(x)+1)/len(x),lw=2.1,color=color[i])
    ax[j].set(xlabel='Error (m)',ylabel='Cumulative fraction',xlim=(0,5),ylim=(0,1.02))
    ax[j].grid(alpha=.22)
    ax[j].set_title(name+'   /   '+str(take.sum()),fontsize=10)
fig.legend([Line2D([0],[0],color=c,lw=3) for c in color[1:]],net[1:],loc='outside lower center',ncol=5,frameon=False)
save(fig,'cdf')
fig,ax=plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
for j,(title,take) in enumerate([('Full coverage',n>=0),('Matched AP coverage',n>=2),('Low coverage',n<2)]):
    for off,i in enumerate([2,3,5]):
        x=np.arange(3)+(off-1)*.24
        v=np.array([error[i][:,take&(f==k)].mean(1) for k in [2,3,4]])
        ax[j].bar(x,v.mean(1),.225,color=color[i])
        ax[j].scatter(np.repeat(x,3)+np.tile([-.04,0,.04],3),v.ravel(),s=11,facecolors='white',edgecolors='#31425c',linewidths=.75,zorder=3)
    ax[j].set(xticks=range(3),xticklabels=['cf02','cf03','cf04'],ylabel='Mean distance error (m)')
    ax[j].set_title(title)
    ax[j].set_axisbelow(True)
    ax[j].grid(axis='y',alpha=.24)
fig.legend([Line2D([0],[0],lw=5,color=color[i]) for i in [2,3,5]],[net[i] for i in [2,3,5]],loc='outside lower center',ncol=3,frameon=False)
save(fig,'folds')
fig,ax=plt.subplots(3,4,figsize=(13,9),layout='constrained')
for j in range(3):
    test=f==j+2
    other=~test
    for k,i in enumerate([-1,2,3,5]):
        a=ax[j,k]
        points=truth if i==-1 else coords[i,0]
        if i==-1:a.scatter(*truth[other].T,c='#cbd4da',s=1.4,alpha=.35,lw=0)
        a.scatter(*points[test].T,c=truth[test,0],s=2,cmap='viridis',lw=0,alpha=.85,vmin=truth[:,0].min(),vmax=truth[:,0].max())
        if j==0:a.set_title('Reference + training area' if i<0 else net[i],fontsize=10)
        if k==0:a.set_ylabel(f'cf0{j+2}    y (m)')
        if j==2:a.set_xlabel('x (m)')
        a.set(xlim=(-20,7),ylim=(-23,4),aspect='equal')
fig.suptitle('Held-out charts   |   Seed 10, raw coordinates   |   color follows reference x',fontsize=14)
save(fig,'charts')
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
recs=list(csv.DictReader(open(root/'retention.csv')))
for a,label in zip(ax,['same','same_multi']):
    rs=[r for r in recs if r['subset']==label and r['file']=='pooled' and r['metric']=='MDE']
    for j,m in enumerate([net[2],net[-1]]):
        r=next(k for k in rs if k['reference']==m)
        for k,key in enumerate(['old_gain','new_gain']):
            g=float(r[key])
            a.bar(j+.34*(k-.5),g,.31,color=['#8095aa','#007962'][k])
            a.text(j+.34*(k-.5),g+.015,f'{g:.3f}',ha='center',fontsize=9)
    a.set(xticks=[0,1],xticklabels=[net[2],net[-1]],ylabel='Reference MDE minus D2 (m)')
    a.set_title(('All original test records' if label=='same' else 'Original test, qualified APs >= 2')+'   /   '+r['n'],fontsize=10)
    a.axhline(0,lw=.9,color='#526a7d')
    a.set_ylim(top=a.get_ylim()[1]*1.15)
fig.legend([Line2D([0],[0],color=c,lw=5) for c in ['#8095aa','#007962']],['S8-B matched','S8-C held out'],loc='outside lower center',ncol=2,frameon=False)
save(fig,'retention')
print('Figures verified',flush=True)
