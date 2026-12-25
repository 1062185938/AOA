from baselines import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mplc
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
   'axes.titleweight':'bold','axes.titlelocation':'left','text.color':'#1b2f42','axes.labelcolor':'#1b2f42','axes.edgecolor':'#a1afbc','figure.constrained_layout.use':True})
figdir=out/'figures'
figdir.mkdir(exist_ok=True)
def save(fig,name):
    fig.savefig(figdir/(name+'.png'),dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)
z=np.load(out/'predictions.npz')
y=z['truth']
xy=z['xy']
e=z['error']
methods=z['method']
arms=list(dict.fromkeys(methods))
colors=dict(zip(arms,['#787f8e','#cd7900','#8062ae','#2368a5','#ad3f37','#249daa','#006641','#ab6c82','#5a6482']))
with open(out/'per_seed.csv') as f:stats=list(csv.DictReader(f))
np.testing.assert_allclose(np.linalg.norm(xy-y,axis=-1),e,atol=2.e-6)
for j,r in enumerate(stats):
    assert methods[j]==r['method'] and str(z['seed'][j])==r['seed'] and abs(float(r['MDE'])-e[j].mean())<1e-5
def panel(ax,arr,title,fixed=True):
    ax.scatter(arr[:,0],arr[:,1],c=y[:,0],s=3.5,linewidths=0,cmap='viridis',alpha=.77,rasterized=True)
    ax.set_title(title,fontsize=10)
    ax.set_aspect('equal')
    if fixed:ax.set(xlim=(-16,5),ylim=(-20,3))
    ax.tick_params(labelsize=8)
fig,axes=plt.subplots(2,3,figsize=(11,7.7))
panel(axes.flat[0],y,'Reference  /  test UE')
for ax,m in zip(axes.flat[1:],['B1','B2','B3','B4','D2']):
    subset=methods==m
    title='B1  /  free frame' if m=='B1' else f'{m}   /   {e[subset][0].mean():.3f} m'
    panel(ax,xy[subset][0],title,m!='B1')
fig.suptitle('S8-B    |    Seed 10   ·   color follows true x   ·   B2 uses 10 training references',fontsize=13)
save(fig,'charts')
for m in ('B2','B3','B4'):
    fig,axes=plt.subplots(2,5,figsize=(15,6.5))
    for j,ax in enumerate(axes.flat):panel(ax,xy[methods==m][j],f'Seed {seeds[j]}    {e[methods==m][j].mean():.3f} m')
    fig.suptitle(m+'    /    All 3,336 positions per seed   ·   raw estimates in meters, color follows true x')
    save(fig,m)
fig,axes=plt.subplots(1,3,figsize=(14,4.3))
show=['B2','B3','B4','D2']
for m in show:
    r=e[methods==m]
    col=colors[m]
    axes[0].plot(np.sort(r.ravel()),np.arange(1,r.size+1)/r.size,color=col,lw=2.2)
    axes[1].plot(seeds,r.mean(1),'.-',ms=7,color=col,lw=1.7)
    axes[2].plot(seeds,np.percentile(r,95,axis=1),'.-',ms=7,color=col,lw=1.7)
axes[0].set(xlabel='Position error (m)',ylabel='Fraction',xlim=(0,3.5),ylim=(0,1.01))
for ax,title in zip(axes,['Cumulative errors','Mean distance error (m)','95th percentile (m)']):
    ax.set_title(title,fontsize=11)
    ax.grid(alpha=.2)
for a in axes[1:]:a.set(xlabel='Seed',xticks=seeds,ylim=(0,a.get_ylim()[1]))
fig.legend([Line2D([0],[0],lw=3,color=colors[m]) for m in show],['B2  |  10 labels','B3  |  30 labels','B4  |  13,345 labels','D2  |  CSI direction'],loc='outside lower center',frameon=False,ncol=4)
save(fig,'comparison')
# Per-seed empirical CDF and AP counts.
extra=[]
for z0 in np.arange(0,5.001,.025):
    for name in arms[1:]:
        a=(e[methods==name]<=z0).mean(1)
        extra.append(dict(method=name,meters=round(z0,3),cdf=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else ''))
write_csv(out/'cdf.csv',extra)
fig,axes=plt.subplots(1,3,figsize=(14,3.6))
for name,k,ax in zip(['B3','B3','B4'],['triplet','coordinate','coordinate'],axes):
    with open(out/'training_loss.csv') as h:
        cube=np.array([float(r[k]) for r in csv.DictReader(h) if r['method']==name]).reshape(10,100)
    ax.plot(range(1,101),cube.mean(0),color=colors[name],lw=2)
    ax.fill_between(range(1,101),cube.min(0),cube.max(0),color=colors[name],alpha=.13)
    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_title(f'{name}   /   '+('time triplet' if k=='triplet' else 'squared distance'),fontsize=11)
    ax.grid(alpha=.2)
save(fig,'losses')
print('OK',arms,flush=True)
