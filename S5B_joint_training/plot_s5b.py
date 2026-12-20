"""Figures using the frozen test plan, common plot scales, and labeled validation curves."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from train_s5b import Treatment,read_json,read_npz


MAIN=['B1','B2','P2','D1','D2','D3','D4','D5','D6']
PALETTE=['#333333','#0072B2','#009E73','#B066B7','#DE7130','#166791','#DC4981','#9A6C21','#347F81']
COLORS=dict(zip(MAIN,PALETTE))


def csv_load(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def numeric(value):
    return float(value) if value not in (None,'') else np.nan


def save(fig,path):
    fig.savefig(path,dpi=154,bbox_inches='tight',pad_inches=.18,facecolor='white')
    plt.close(fig)


class Figures:
    def __init__(self,cfg,root,output):
        self.root,self.output=root,output
        self.plan=read_json(root/'selected_plan.json')
        self.seeds=self.plan['formal_seeds']
        self.cfg=cfg
        self.ref_path=Path(cfg['data_dir'])
        s5a=Path(cfg['s5a_dir'])
        b=np.asarray(read_json(s5a/'run01/grid_definition.json')['grid_bounds_m'])
        r=np.asarray(read_json(s5a/'run01/alignment.json')['legacy_rotation'])
        corners=np.array([(x,y) for x in b[0] for y in b[1]])@r
        self.limits=list(zip(corners.min(axis=0),corners.max(axis=0)))
        self.ap=np.load(self.ref_path/'AP_pos.npy')[:,:2]
        self.split=read_npz(root/'split_indices.npz')
        self.truth=np.load(self.ref_path/'UE_pos.npy')[:,:2]
        self.rgb=(self.truth-self.truth.min(axis=0))/np.maximum(np.ptp(self.truth,axis=0),1e-6)
        self.rgb=np.column_stack((.15+.72*self.rgb,np.full(len(self.truth),.34)))

    def path(self,method,seed):
        setting=Treatment(**self.plan['methods'][method])
        return self.root/'formal'/setting.key()/f'seed{seed}'

    def records(self,method,seed):
        name='test_b2.npz' if method=='B2' else 'test_base.npz'
        return read_npz(self.path(method,seed)/name)

    def chart(self,ax,xy,ids,*,absolute=True,title=''):
        ax.scatter(xy[:,0],xy[:,1],s=2.5,c=self.rgb[ids],alpha=.77,linewidths=0)
        if absolute:
            ax.scatter(*self.ap.T,marker='^',c='#222222',s=27,label='AP')
            ax.set(xlim=self.limits[0],ylim=self.limits[1],xlabel='x (m)',ylabel='y (m)')
        else:
            ax.set(xlabel='Raw chart x',ylabel='Raw chart y')
        ax.set_title(title,fontsize=10)
        ax.set_aspect('equal','box')
        ax.grid(alpha=.16)

    def charts(self):
        seed=self.seeds[0]
        ids=self.split['test']
        fig,ax=plt.subplots(figsize=(6.1,5.3),layout='constrained')
        for file in (2,3,4):
            selected=self.split['file_number']==file
            ax.plot(*self.truth[selected].T,linewidth=.56,alpha=.7,label=f'cf{file:02d}')
        self.chart(ax,self.truth[ids],ids,title='Recorded UE trajectory and original test samples')
        ax.legend(fontsize=8)
        save(fig,self.output/'ground_truth_trajectory.png')

        fig,axes=plt.subplots(3,3,figsize=(13,11.8),layout='constrained')
        for ax,method in zip(axes.flat,MAIN):
            d=self.records(method,seed)
            title=method+(' · label-aligned' if method=='B2' else (' · arbitrary axes' if method=='B1' else ' · raw output'))
            self.chart(ax,d['predicted_xy'],ids,absolute=method!='B1',title=title)
        fig.suptitle(f'Test channel charts · seed {seed}')
        save(fig,self.output/'test_charts_seed10.png')

        best=self.plan['best_direction_val_xy']
        for method in dict.fromkeys(['B1','P2','D6',best]):
            fig,axes=plt.subplots(2,5,figsize=(16.5,6.9),layout='constrained')
            for ax,seed in zip(axes.flat,self.seeds):
                d=self.records(method,seed)
                self.chart(ax,d['predicted_xy'],ids,absolute=method!='B1',title=f'{method} · seed {seed}')
            fig.suptitle(f'{method} · channel charts across 10 paired seeds')
            save(fig,self.output/f'seed_comparison_{method}.png')

        fig,axes=plt.subplots(2,3,figsize=(12.8,8.5),layout='constrained')
        compare=['P2','D6','D6_CSI',best]
        self.chart(axes.flat[0],self.truth[ids],ids,title='UE reference')
        for ax,method in zip(list(axes.flat)[1:],compare):
            d=self.records(method,self.seeds[0])
            ax.scatter(*self.truth[ids].T,s=3,c='#202020',alpha=.2,linewidths=0)
            self.chart(ax,d['predicted_xy'],ids,title=f'{method} · direct XY, seed {self.seeds[0]}')
        axes.flat[-1].set_axis_off()
        fig.suptitle('Raw positioning estimates over the test trajectory')
        save(fig,self.output/'raw_coordinates_overlay.png')

        fig,axes=plt.subplots(2,4,figsize=(14,7.6),layout='constrained')
        for ax,method in zip(axes.flat,MAIN[1:]):
            d=[self.records(method,seed).get('position_error_m') for seed in self.seeds]
            errors=np.mean([a for a in d if a is not None],axis=0) if any(a is not None for a in d) else np.full(len(ids),np.nan)
            im=ax.scatter(*self.truth[ids].T,c=errors,s=6,cmap='magma',norm=Normalize(0,6),linewidths=0)
            ax.scatter(*self.ap.T,c='#8696a2',marker='^',s=23)
            ax.set(xlim=self.limits[0],ylim=self.limits[1],title=method,xlabel='x (m)',ylabel='y (m)',aspect='equal')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Per-sample mean test error across seeds (m)',extend='max',shrink=.82)
        save(fig,self.output/'spatial_position_error.png')

    def perf(self):
        summary={r['method']:r for r in csv_load(self.root/'summary_scores.csv')}
        group=csv_load(self.root/'ap_count_summary.csv')
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.65),layout='constrained',sharey=True)
        for ax,labels in zip(axes,(MAIN[1:],['P2','D6','D6_CSI',self.plan['best_direction_val_xy']])):
            xx=np.linspace(0,20,401)
            for i,method in enumerate(dict.fromkeys(labels)):
                arrays=[self.records(method,seed).get('position_error_m') for seed in self.seeds]
                cdf=np.array([np.searchsorted(np.sort(x),xx,side='right')/len(x) for x in arrays if x is not None])
                if len(cdf):
                    color=COLORS.get(method,PALETTE[i+1])
                    ax.plot(xx,cdf.mean(axis=0),label=method,color=color,linewidth=1.4,linestyle='--' if method.endswith('CSI') else '-')
            ax.set(xlabel='Direct positioning error (m)',ylabel='Mean cumulative fraction',ylim=(0,1.02))
            ax.grid(alpha=.22)
            ax.legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
        axes[0].set_title('Baselines and direction losses')
        axes[1].set_title('P2 and validation selection protocols')
        save(fig,self.output/'test_position_cdf.png')

        fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),layout='constrained')
        qs=[f'Q{i}' for i in range(6)]
        for ax,key,units in zip(axes,('MDE','P95'),('Test MDE (m)','Test P95 (m)')):
            y=[numeric(summary[q][key+'_mean']) for q in qs]
            sd=[numeric(summary[q][key+'_sd']) for q in qs]
            ax.bar(qs,y,yerr=sd,color=['#789fb5','#166791','#75aee2','#75aee2','#75aee2','#239686'],capsize=3)
            ax.set(ylabel=units,xlabel='CSI quality weights');ax.grid(axis='y',alpha=.20)
        save(fig,self.output/'quality_ablation.png')

        fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained',sharey=True)
        for ax,axis in zip(axes,('H','HV')):
            for method in ['P2','D2','D3','D4','D5','D6']:
                items=[r for r in group if r['method']==method and r['axis']==axis]
                ax.errorbar([int(r['ap_count']) for r in items],[numeric(r['MDE_mean']) for r in items],
                            yerr=[numeric(r['MDE_sd']) for r in items],color=COLORS[method],label=method,marker='o',capsize=2)
            sizes=[r['records'] for r in group if r['method']=='P2' and r['axis']==axis]
            ax.set(xticks=range(5),xticklabels=[f'{i}\n(n={n})' for i,n in enumerate(sizes)],xlabel=f'{axis} qualified AP count',
                   ylabel='Test MDE (m)')
            ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8,ncol=2)
        save(fig,self.output/'qualified_ap_counts.png')

    def scans(self):
        rows=csv_load(self.root/'validation_scan.csv')
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.3),layout='constrained')
        settings=[('D1','Q0'),('D2','Q1'),('D4','Q1'),('D6','Q0'),('D6','Q1')]
        for i,(name,quality) in enumerate(settings):
            selected=sorted((r for r in rows if r['method']==name and r['quality']==quality),key=lambda r:numeric(r['lambda_h']))
            for ax,metric in zip(axes,('val_mde_m','csi_score')):
                ax.plot([numeric(r['lambda_h']) for r in selected],[numeric(r[metric]) for r in selected],
                        'o-',color=PALETTE[i+1],label=f'{name} {quality}',markersize=4)
        for ax,y in zip(axes,('Validation MDE (m)','Coordinate-free validation score')):
            ax.set(xscale='log',xlabel='Horizontal loss weight',ylabel=y)
            ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8,ncol=2)
        save(fig,self.output/'horizontal_weight_scan.png')

        fig,axes=plt.subplots(1,2,figsize=(11.2,4.3),layout='constrained')
        for ax,name in zip(axes,('D3','D5')):
            h=sorted(set(numeric(r['lambda_h']) for r in rows if r['method']==name))
            for i,weight in enumerate(h):
                items=sorted((r for r in rows if r['method']==name and numeric(r['lambda_h'])==weight),key=lambda r:numeric(r['lambda_v']))
                ax.plot([numeric(r['lambda_v'])/weight for r in items],[numeric(r['val_mde_m']) for r in items],
                        'o-',label=f'λh={weight:g}',color=PALETTE[i+1])
            ax.set(xscale='log',xlabel='Vertical weight ratio β',ylabel='Validation MDE (m)',title=name)
            ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9)
        save(fig,self.output/'vertical_weight_scan.png')

        methods=['B1','P2','D1','D2','D3','D4','D5','D6']
        fig,axes=plt.subplots(2,3,figsize=(13.4,7.7),layout='constrained')
        for method in methods:
            logs=[csv_load(self.path(method,seed)/'loss.csv') for seed in self.seeds]
            for ax,col in zip(axes.flat,('total','triplet','bilateration','box','h','v')):
                z=np.array([[numeric(r[col]) for r in log] for log in logs])
                if not np.any(z>0):
                    continue
                x=np.arange(1,z.shape[1]+1)
                avg=np.nanmean(z,axis=0)
                sd=np.nanstd(z,axis=0,ddof=1)
                ax.plot(x,avg,color=COLORS[method],label=method,linewidth=1.25)
                ax.fill_between(x,np.maximum(avg-sd,0),avg+sd,color=COLORS[method],alpha=.12)
                ax.set(xlabel='Epoch',ylabel=col,title=col.capitalize())
                ax.grid(alpha=.2)
        for ax in axes.flat:
            ax.legend(loc='upper right',frameon=False,fontsize=8,ncol=2)
        save(fig,self.output/'training_loss_curves.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=Path('config.json'),type=Path)
    args=parser.parse_args()
    cfg=read_json(args.config)
    root=Path(cfg['output_dir'])
    output=root/'figures'
    output.mkdir(exist_ok=True)
    plots=Figures(cfg,root,output)
    plots.charts()
    plots.perf()
    plots.scans()


if __name__=='__main__':
    main()
