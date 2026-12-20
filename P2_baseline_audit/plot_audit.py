"""Plot saved chart geometry, train-fit diagnostic errors and archived training traces."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from audit_p2 import read_json,read_npz


FILENAMES={2:'#1576A0',3:'#BB5E00',4:'#477E52'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def save(fig,path):
    fig.savefig(path,dpi=170,bbox_inches='tight',pad_inches=.16,facecolor='white')
    plt.close(fig)


def charts(root,out):
    data=read_npz(root/'checkpoint_xy.npz')
    ap=read_npz(root/'geometry_observations.npz')
    board=ap['box_xy']
    test=data['test_index']
    truth=data['true_xy'][test]
    file_no=ap['file_number'][test]
    diag=list(data['frame']).index('rigid_O2')
    all_diag=data['test_prediction']@data['fitted_on_train_matrix'][:,diag]+data['fitted_on_train_shift'][:,diag,None,:]
    ext=np.concatenate((truth,data['test_prediction'].reshape(-1,2),all_diag.reshape(-1,2),
                        ap['ap_xy'],board.reshape(-1,2)))
    limits=np.column_stack((np.floor(ext.min(0))-.3,np.ceil(ext.max(0))+.3))
    mirror={(r['cohort'],int(r['seed'])):int(r['handedness']) for r in rows(root/'seed_structure_and_mirror.csv')}
    compare={(r['cohort'],int(r['seed']),r['frame']):r for r in rows(root/'seed_alignment_errors.csv') if r['split']=='test'}

    def panel(ax,y,label):
        for group,b in enumerate(board[:2]):
            lo,hi=b
            ax.add_patch(Rectangle(lo,*(hi-lo),fill=False,edgecolor='#a7a9b0',
                                   linewidth=.65,linestyle='--' if group else ':'))
        for cap,color in FILENAMES.items():
            sel=file_no==cap
            ax.scatter(y[sel,0],y[sel,1],s=3.0,color=color,alpha=.73,linewidths=0,rasterized=True)
        ax.scatter(*truth.T,s=3.5,facecolors='none',edgecolors='#282c33',alpha=.19,linewidths=.4,rasterized=True)
        ax.scatter(*ap['ap_xy'].T,s=25,color='#1a2029',marker='^',zorder=3)
        ax.set(xlim=limits[0],ylim=limits[1],aspect='equal',title=label)
        ax.title.set_fontsize(10)
        ax.grid(alpha=.13)

    handles=[Line2D([],[],marker='o',color=c,linewidth=0,label=f'cf{k:02} prediction') for k,c in FILENAMES.items()]
    handles.extend([Line2D([],[],marker='o',markerfacecolor='none',markeredgecolor='#282c33',linewidth=0,label='UE reference'),
                    Line2D([],[],marker='^',color='#1a2029',linewidth=0,label='AP'),Line2D([],[],linestyle=':',
                                                                                       color='#a7a9b0',label='LoS boxes')])
    for frame,positions,filename,headline in [
         ('raw',data['test_prediction'],'p2_seeds_raw.png','P2 · raw test outputs across 10 seeds'),
         ('rigid_O2',all_diag,'p2_seeds_reflection_diagnostic.png',
          'P2 · test outputs under rigid transforms fitted on training coordinates · diagnosis only')]:
        fig,ax=plt.subplots(2,5,figsize=(15.8,7.3),sharex=True,sharey=True)
        for i,axis in enumerate(ax.ravel(),start=1):
            seed=int(data['seed'][i]);same=mirror['S5B',seed]>0
            r=compare['S5B',seed,frame]
            title=f'Seed {seed} · {"same" if same else "reflected"} raw orientation\nMDE {float(r["MDE"]):.2f} m · P95 {float(r["P95"]):.2f} m'
            panel(axis,positions[i],title)
        fig.supxlabel('x (m)',y=.07)
        fig.supylabel('y (m)',x=.04)
        fig.suptitle(headline)
        fig.legend(handles=handles,loc='lower center',ncol=len(handles),frameon=False)
        fig.subplots_adjust(bottom=.13,top=.86,wspace=.16,hspace=.34)
        save(fig,out/filename)

    fig,axes=plt.subplots(1,2,figsize=(9.8,5.1),sharex=True,sharey=True)
    for i,(cohort,axis) in enumerate(zip(('historical','S5B'),axes)):
        r=compare[cohort,10,'raw']
        panel(axis,data['test_prediction'][i],
              f'{"Historical" if i==0 else "S5-B"} · seed 10\nMDE {float(r["MDE"]):.3f} m · P95 {float(r["P95"]):.3f} m')
        axis.set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False)
    fig.subplots_adjust(bottom=.21,top=.86)
    save(fig,out/'p2_seed10_side_by_side.png')


def error_comparison(root,out):
    alignment=rows(root/'seed_alignment_errors.csv')
    frames=['raw','rigid_SO2','rigid_O2','similarity_SO2','similarity_O2','affine']
    tags=['Raw','Rigid\nSO(2)','Rigid\nO(2)','Similarity\nSO(2)','Similarity\nO(2)','Affine']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
    for ax,metric in zip(axes,('MDE','P95')):
        val=np.array([[float(next(r[metric] for r in alignment if r['cohort']=='S5B' and int(r['seed'])==seed
                                  and r['frame']==f and r['split']=='test')) for f in frames] for seed in range(10,20)])
        for i,y in enumerate(val):
            ax.plot(range(len(frames)),y,'o-',markersize=3,color='#116D8F' if i==0 else '#a65734',
                    alpha=.85 if i==0 else .25,label='Seed 10' if i==0 else ('Reflected seeds' if i==1 else None))
        ax.plot(range(len(frames)),val.mean(axis=0),'s--',color='#282d36',label='Ten-seed mean',markersize=4)
        ax.set(xticks=range(len(frames)),xticklabels=tags,ylabel=f'Test {metric} (m)')
        ax.grid(axis='y',alpha=.25)
        ax.legend(frameon=False)
    fig.suptitle('Error after train-fitted transformations · raw estimates remain the main result')
    save(fig,out/'test_alignment_comparison.png')


def geometry_plot(root,out):
    a=read_npz(root/'geometry_observations.npz')
    idx=a['train_index']
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.2),layout='constrained')
    for p,c,name in zip(a['power_db'][idx].T,['#1576A0','#BB5E00','#477E52','#8C669D'],'ABCD'):
        xs=np.sort(p)
        axes[0].plot(xs,np.arange(1,len(p)+1)/len(p),color=c,label=f'AP {name}',lw=1.5)
    axes[0].axvline(15,linestyle='--',color='#3c4045',label='15 dB threshold',lw=1)
    axes[0].set(xlabel='20 log₁₀ ‖13-tap CIR‖ per AP (dB)',ylabel='Training-record cumulative fraction')
    axes[0].legend(loc='lower right',frameon=False)
    q=a['valid_ap'][idx].sum(axis=1)
    pair=a['valid_pairs'][idx].sum(axis=(1,2))>0
    count=np.bincount(q,minlength=5)
    bar_x=np.arange(5)
    axes[1].bar(bar_x,count/len(idx),label='All records',color='#9cbacd',width=.7)
    axes[1].bar(bar_x,np.bincount(q[pair],minlength=5)/len(idx),label='At least one eligible AP pair',color='#136d94',width=.7)
    for x,n in enumerate(count):
        axes[1].annotate(f'{n:,}',(x,n/len(idx)),xytext=(0,4),textcoords='offset points',
                         ha='center',va='bottom',fontsize=9)
    axes[1].set(xticks=bar_x,xlabel='Number of LoS-qualified APs',ylabel='Fraction of original training split',ylim=(0,max(count/len(idx))+.15))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
    save(fig,out/'ap_power_and_coverage.png')


def loss_plots(root,out):
    loss=rows(root/'training_loss_history.csv')
    grad=rows(root/'training_gradient_history.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7.3),layout='constrained',sharex=True)
    for ax,k in zip(axes.flat,('total','triplet','bilateration','box')):
        for seed in range(10,20):
            rr=[r for r in loss if r['cohort']=='S5B' and int(r['seed'])==seed]
            ax.plot([int(r['epoch']) for r in rr],[float(r[k]) for r in rr],
                    color='#14757c',alpha=.93 if seed==10 else .24,label='S5-B seed 10' if seed==10 else None)
        if k=='total':
            prior=[r for r in loss if r['cohort']=='historical']
            ax.plot([int(r['epoch']) for r in prior],[float(r['total']) for r in prior],color='#ac5229',
                    label='Historical seed 10',linestyle='--',linewidth=1.6)
        ax.set(yscale='log',title={'total':'Total','triplet':'Time triplet','bilateration':'Bilateration','box':'LoS box'}[k],
               xlabel='Epoch',ylabel='Mean batch loss')
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle('Archived loss traces · historical archive provides total only')
    save(fig,out/'training_loss_audit.png')

    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    ep=[1,25,50,75,100]
    for k,c in zip(('total','triplet','bilateration','box'),('#202831','#14757c','#b55d24','#8171a3')):
        y=np.array([[float(r[f'grad_{k}']) for r in grad if int(r['epoch'])==n and int(r['batch'])==1] for n in ep])
        ax.errorbar(ep,y.mean(axis=1),yerr=y.std(axis=1,ddof=1),label=k,color=c,fmt='o-',capsize=3)
    ax.set(xticks=ep,xlabel='Recorded epoch, first batch',ylabel='Parameter gradient L2 norm',
           title='S5-B gradient snapshots across seeds · mean ± SD')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    save(fig,out/'training_gradient_audit.png')


def main():
    root=Path(read_json('config.json')['output_dir'])
    out=root/'figures'
    out.mkdir(exist_ok=True)
    charts(root,out)
    error_comparison(root,out)
    geometry_plot(root,out)
    loss_plots(root,out)
    print(f'{len(list(out.glob("*.png")))} audit figures',flush=True)


if __name__=='__main__':
    main()
