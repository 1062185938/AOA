"""Draw phase geometry comparisons and measured quality/coverage summaries."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from geometry_s3 import APS, read_json


GROUPS=('E0','E1','E2')
METHODS=('M0','M1','M2')
COLORS=('#405365','#ae6432','#087e8b')
LINESTYLES=('-',':','-')
PHASE_TICKS=[-np.pi,-np.pi/2,0,np.pi/2,np.pi]
PHASE_LABELS=['−π','−π/2','0','π/2','π']


def save(fig,out,title):
    fig.suptitle(title,weight='bold')
    fig.savefig(out,dpi=155,bbox_inches='tight',pad_inches=0.10)
    plt.close(fig)


def rows(path):
    with path.open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def spatial(out, sections, data, spec, title, error=False):
    fig,axes=plt.subplots(len(sections),4,figsize=(11.8,2.64*len(sections)),sharex=True,sharey=True,layout='constrained',squeeze=False)
    for row,(label,select,phase) in enumerate(sections):
        xyz=data['ue_xyz_m'][select]
        for a,ap in enumerate(spec['aps']):
            ax=axes[row,a]
            plot=ax.scatter(xyz[:,0],xyz[:,1],c=phase[select,a,0],s=4,linewidths=0,
                cmap='magma' if error else 'twilight_shifted',vmin=0 if error else -np.pi,
                vmax=180 if error else np.pi,rasterized=True)
            x,y,_=ap['center_m']
            dx,dy,_=ap['front']
            ax.scatter(x,y,marker='^',color='#2b6079',s=25,zorder=4)
            ax.annotate('',xy=(x+dx,y+dy),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#2b6079','linewidth':0.8})
            ax.set_aspect('equal')
            ax.grid(alpha=0.13)
            if row==0:
                first,second=ap['channels'][0][:2]
                ax.set_title(f'AP {APS[a]} · ch {first}→{second}',fontsize=10,weight='bold')
            if a==0:
                ax.set_ylabel(f'{label}\nY (m)')
            if row==len(sections)-1:
                ax.set_xlabel('X (m)')
    color=fig.colorbar(plot,ax=axes,shrink=0.76,label='Absolute circular error (deg)' if error else 'Phase (rad)',
                       ticks=[0,45,90,135,180] if error else PHASE_TICKS)
    if not error:
        color.ax.set_yticklabels(PHASE_LABELS)
    save(fig,out,title)


def paired_scatter(out,data,display):
    fig,axes=plt.subplots(3,4,figsize=(10.7,8.6),layout='constrained',sharex=True,sharey=True)
    for g,group in enumerate(GROUPS):
        for a,ap in enumerate(APS):
            ax=axes[g,a]
            plot=ax.scatter(data['theory_exact_rad'][display,a,0],data['phase_rad'][display,g,a,0],
                c=data['r_sub'][display,g,a,0],vmin=0,vmax=1,cmap='viridis',s=4.6,alpha=0.60,linewidths=0,rasterized=True)
            ax.plot([-np.pi,np.pi],[-np.pi,np.pi],color='#263645',linewidth=0.7,linestyle='--')
            ax.set(xlim=(-np.pi,np.pi),ylim=(-np.pi,np.pi),aspect='equal',xticks=PHASE_TICKS,yticks=PHASE_TICKS,
                   xticklabels=PHASE_LABELS,yticklabels=PHASE_LABELS)
            ax.grid(alpha=0.14)
            if g==0:
                ax.set_title(f'AP {ap} · P1',weight='bold')
            if a==0:
                ax.set_ylabel(f'{group}\nMeasured (rad)')
            if g==2:
                ax.set_xlabel('Exact geometry (rad)')
    fig.colorbar(plot,ax=axes,label='Subcarrier coherence',shrink=0.72)
    save(fig,out,'Exact geometry versus measured phase · cf02–cf04')


def distributions(out,data):
    fig,axes=plt.subplots(2,2,figsize=(10.1,6.2),layout='constrained')
    grid=np.linspace(0,180,721)
    groups=[(name,data['error_rad'][:,g]) for g,name in enumerate(GROUPS)]
    fusion=[('M0',data['error_rad'][:,2]),('M1',data['fused_error_rad'][:,2,0]),('M2',data['fused_error_rad'][:,2,1])]
    for i,series in enumerate((groups,fusion)):
        left,right=axes[i]
        for k,(name,error) in enumerate(series):
            degrees=np.rad2deg(error.ravel())
            valid=degrees[np.isfinite(degrees)]
            style=LINESTYLES[k] if i==0 else ('-', '--', '-')[k]
            left.hist(valid,bins=np.linspace(-180,180,97),histtype='step',density=True,color=COLORS[k],linestyle=style,
                      linewidth=1.35,label=name)
            sorted_abs=np.sort(np.abs(valid))
            right.plot(grid,np.searchsorted(sorted_abs,grid,side='right')/len(sorted_abs),style,color=COLORS[k],linewidth=1.45,label=name)
        left.set(xlim=(-180,180),xticks=[-180,-90,0,90,180],xlabel='Signed wrapped error (deg)',ylabel='Density')
        right.set(xlim=(0,180),ylim=(0,1),xlabel='Absolute wrapped error (deg)',ylabel='Empirical cumulative fraction')
        left.set_title('M0 · preprocessing comparison' if i==0 else 'E2 · M0 and AP fusion')
        left.grid(alpha=0.14)
        right.grid(alpha=0.14)
        right.legend(frameon=False,loc='lower right',fontsize=8)
    save(fig,out,'Circular error distributions against exact propagation geometry')


def quality_relationship(out,table):
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.8),sharey=True,layout='constrained')
    for ax,quality,axis_name in zip(axes,('R_sub','R_pair','SNR'),('Subcarrier coherence','Six-pair circular coherence','SNR (recorded scale)')):
        for m,method in enumerate(METHODS):
            selected=[row for row in table if (row['group'],row['method'],row['quality'],row['ap'])==('E2',method,quality,'ALL')]
            y=[float(x['mae_deg']) if x['mae_deg'] else np.nan for x in selected]
            x=np.arange(len(y))
            ax.plot(x,y,'-o',markersize=3.5,color=COLORS[m],label=method)
        labels=[f"{float(r['lower']):g}–{float(r['upper']):g}".replace('-inf','−∞').replace('inf','∞') for r in selected]
        ax.set(xticks=x,xticklabels=labels,xlabel=axis_name,ylim=(0,None))
        ax.tick_params(axis='x',labelrotation=36,labelsize=8)
        ax.grid(alpha=0.17)
    # The shared limit must account for maxima in all three panels.
    upper=10*np.ceil((4+max(float(r['mae_deg']) for r in table if r['group']=='E2' and r['ap']=='ALL' and r['mae_deg']))/10)
    axes[0].set_ylim(0,upper)
    axes[0].set_ylabel('Mean absolute circular error (deg)')
    axes[-1].legend(frameon=False)
    save(fig,out,'E2 quality bins · M0 uses pair R/SNR, M1 and M2 use AP quality')


def thresholds(out,table):
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.3),layout='constrained')
    left,right=axes
    for k,split in enumerate(('ALL','validation','test')):
        selection=[row for row in table if (row['group'],row['method'],row['split'])==('E2','M2',split)
                   and row['policy'] in ('all','R_pair') and int(row['n'])>0]
        x=np.array([100*float(row['obs_coverage']) for row in selection])
        y=np.array([float(row['p95_abs_deg']) for row in selection])
        left.plot(x,y,'-o',color=COLORS[k],markersize=3.7,label=split)
    left.set(xlim=(0,102),xlabel='Retained AP observations (%)',ylabel='Absolute phase error P95 (deg)',title='E2 M2 · R_pair thresholds')
    left.legend(frameon=False)
    left.grid(alpha=0.18)
    subset=[row for row in table if (row['group'],row['method'],row['split'])==('E2','M2','test') and row['policy'] in ('all','R_pair')]
    x=np.arange(len(subset))
    bottom=np.zeros(len(subset))
    for n,color in enumerate(('#d9e1e7','#acc5cc','#64a4ae','#2d7d8e','#164e6a')):
        part=np.array([100*float(row[f'fraction_{n}_ap']) for row in subset])
        right.bar(x,part,bottom=bottom,color=color,width=0.83,label=f'{n} AP')
        bottom += part
    right.set(xticks=x,xticklabels=[row['r_pair_min'] or '0' for row in subset],ylim=(0,100),
              ylabel='Records (%)',xlabel='Minimum R_pair',title='Qualified AP count · original test')
    right.legend(loc='upper center',bbox_to_anchor=(0.5,-0.16),ncols=5,frameon=False,fontsize=8)
    save(fig,out,'Quality threshold tradeoff and per-record AP availability')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cfg=read_json(args.config)
    spec=read_json(cfg['geometry_path'])
    with np.load(args.out/'s3_observations.npz',allow_pickle=False) as source:
        data={key:source[key] for key in ('ue_xyz_m','raw_index','file_number','phase_rad','r_sub','theory_exact_rad','error_rad','fused_error_rad')}
    plot_mask=data['raw_index']%cfg['figure_stride']==0
    by_file=[(f'cf{k:02d}',plot_mask&(data['file_number']==k)) for k in (2,3,4)]
    spatial(args.out/'theory_phase_spatial.png',[(label,mask,data['theory_exact_rad']) for label,mask in by_file],data,spec,
            'Exact theoretical phase on the first horizontal pair · cf02–cf04')
    spatial(args.out/'measured_phase_spatial.png',[(group,by_file[0][1],data['phase_rad'][:,g]) for g,group in enumerate(GROUPS)],data,spec,
            'Measured phase under E0, E1 and E2 · cf02 first horizontal pair')
    spatial(args.out/'phase_error_spatial.png',[(label,mask,np.abs(np.rad2deg(data['error_rad'][:,2]))) for label,mask in by_file],data,spec,
            'E2 absolute error against exact propagation · first horizontal pair',error=True)
    paired_scatter(args.out/'measured_vs_theory.png',data,plot_mask)
    distributions(args.out/'phase_error_histogram_cdf.png',data)
    quality_relationship(args.out/'quality_error_relationship.png',rows(args.out/'quality_bins.csv'))
    thresholds(args.out/'threshold_coverage.png',rows(args.out/'quality_thresholds.csv'))


if __name__=='__main__':
    main()
