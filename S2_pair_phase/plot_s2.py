"""Visualize measured phase, circular agreement, coherence and distance bins."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


GROUPS = ('E0 raw', 'E1 global STO', 'E2 REFTX')
COLORS = ('#3d5161', '#ac5c2d', '#087e8b')
STYLES = ('-', ':', '-')
APS = 'ABCD'
TICKS = [-np.pi,-np.pi/2,0,np.pi/2,np.pi]
TICKTEXT = ['−π','−π/2','0','π/2','π']


def save(fig,path,title):
    fig.suptitle(title,weight='bold')
    fig.savefig(path,dpi=153,bbox_inches='tight',pad_inches=0.1)
    plt.close(fig)


def periodic_color(fig, axes, artist, label='Circular mean phase (rad)'):
    scale = fig.colorbar(artist,ax=axes,ticks=TICKS,label=label,shrink=0.77)
    scale.ax.set_yticklabels(TICKTEXT)


def spatial_points(ax, xy, radians, ap):
    artist = ax.scatter(xy[:,0],xy[:,1],c=radians,cmap='twilight_shifted',vmin=-np.pi,vmax=np.pi,
                        s=3.5,linewidths=0,rasterized=True)
    x,y,_ = ap['center_m']
    dx,dy,_ = ap['front']
    ax.scatter(x,y,s=23,marker='^',color='#33455d',zorder=4)
    ax.annotate('',xy=(x+dx,y+dy),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#33455d','linewidth':0.85})
    ax.set_aspect('equal')
    ax.grid(alpha=0.13)
    return artist


def spatial_panels(out, xyz, file_number, sample_index, phase, aps, step):
    draw = sample_index%step==0
    first = (file_number==2)&draw
    for a,ap in enumerate(aps):
        fig,axes = plt.subplots(3,6,figsize=(16.1,8.0),sharex=True,sharey=True,layout='constrained')
        for g,group in enumerate(GROUPS):
            for p in range(6):
                ax = axes[g,p]
                artist = spatial_points(ax,xyz[first],phase[first,g,a,p],ap)
                row,col = divmod(p,3)
                left,right = ap['channels'][row][col:col+2]
                if g==0:
                    ax.set_title(f'P{p+1} · ch {left}→{right}',fontsize=10)
                if p==0:
                    ax.set_ylabel(f'{group}\nY (m)')
                if g==2:
                    ax.set_xlabel('X (m)')
        periodic_color(fig,axes,artist)
        save(fig,out/f'spatial_cf02_ap_{APS[a]}.png',f'cf02 AP {APS[a]} · six horizontal pairs under E0, E1 and E2')
    fig,axes = plt.subplots(3,4,figsize=(11.2,8.2),sharex=True,sharey=True,layout='constrained')
    for i,number in enumerate((2,3,4)):
        selection = (file_number==number)&draw
        for a,ap in enumerate(aps):
            ax=axes[i,a]
            artist=spatial_points(ax,xyz[selection],phase[selection,2,a,0],ap)
            if i==0:
                ax.set_title(f'AP {APS[a]} · P1',weight='bold')
            if a==0:
                ax.set_ylabel(f'cf{number:02d}\nY (m)')
            if i==2:
                ax.set_xlabel('X (m)')
    periodic_color(fig,axes,artist)
    save(fig,out/'spatial_e2_three_recordings.png','Calibrated phase for the first horizontal pair across cf02–cf04')


def read_stats(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def agreement_plot(out):
    rows = read_stats(out/'pair_agreement.csv')
    fig,axes = plt.subplots(3,4,figsize=(10.6,8.3),layout='constrained')
    for g,group in enumerate(GROUPS):
        for a,ap in enumerate(APS):
            ax=axes[g,a]
            matrix=np.zeros((6,6))
            for row in rows:
                if (row['file_id'],row['group'],row['ap'])==('ALL',group[:2],ap):
                    i,j=int(row['pair_1'])-1,int(row['pair_2'])-1
                    matrix[i,j]=matrix[j,i]=float(row['mean_abs_circular_deg'])
            artist=ax.imshow(matrix,vmin=0,vmax=180,cmap='magma')
            ax.set(xticks=range(6),yticks=range(6),xticklabels=range(1,7),yticklabels=range(1,7))
            for i in range(6):
                for j in range(6):
                    ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=7.7,
                            color='white' if matrix[i,j]<98 else '#202028')
            if g==0:
                ax.set_title(f'AP {ap}',weight='bold')
            if a==0:
                ax.set_ylabel(group)
            if g==2:
                ax.set_xlabel('Horizontal pair number')
    fig.colorbar(artist,ax=axes,label='Mean absolute circular separation (deg)',shrink=0.76)
    save(fig,out/'six_pair_agreement.png','Within-AP comparison of all six horizontal pairs · cf02–cf04')


def calibration_plot(out, phase, r, draw):
    fig,axes = plt.subplots(2,4,figsize=(11.3,5.9),layout='constrained')
    for a,ap in enumerate(APS):
        top,bottom=axes[:,a]
        artist=top.scatter(phase[draw,0,a,0],phase[draw,2,a,0],c=r[draw,2,a,0],cmap='viridis',vmin=0,vmax=1,
                           s=4.5,alpha=0.55,linewidths=0,rasterized=True)
        top.plot([-np.pi,np.pi],[-np.pi,np.pi],color='#303841',linestyle='--',linewidth=0.65)
        top.set(xlim=(-np.pi,np.pi),ylim=(-np.pi,np.pi),aspect='equal',xticks=TICKS,yticks=TICKS,
                xticklabels=TICKTEXT,yticklabels=TICKTEXT,title=f'AP {ap} · P1',xlabel='E0 phase (rad)')
        delta=np.rad2deg(np.abs(np.angle(np.exp(1j*(phase[:,2,a]-phase[:,0,a])))))
        bottom.hist(delta[np.isfinite(delta)],bins=np.linspace(0,180,37),density=True,color='#307f90')
        bottom.set(xlim=(0,180),xticks=[0,45,90,135,180],xlabel='|wrapped E2 − E0| (deg)')
        if a==0:
            top.set_ylabel('E2 phase (rad)')
            bottom.set_ylabel('Density · all six pairs')
        bottom.grid(alpha=0.14)
    fig.colorbar(artist,ax=axes[0],label='E2 subcarrier R',shrink=0.78)
    save(fig,out/'calibration_before_after.png','Paired comparison before and after file-specific REFTX calibration')


def time_plot(out, timestamp, file_number, phase, cfg):
    number = int(cfg['time_plot_file'][2:])
    origin = float(timestamp[file_number==number].min())
    elapsed = timestamp.astype(np.float64)-origin
    start=cfg['time_plot_start_after_file_s']
    stop=start+cfg['time_plot_duration_s']
    selected=(file_number==number)&(elapsed>=start)&(elapsed<=stop)
    time=elapsed[selected]
    assert len(time)>1
    fig,axes=plt.subplots(4,3,figsize=(11.4,8.3),sharex=True,sharey=True,layout='constrained')
    for a,ap in enumerate(APS):
        for g,group in enumerate(GROUPS):
            ax=axes[a,g]
            y=phase[selected,g,a,0]
            segments=np.column_stack((y[:-1],y[1:],np.full(len(y)-1,np.nan)))
            discontinuity=(np.abs(np.diff(y))>np.pi)|(np.diff(time)>cfg['time_stability_max_gap_s'])
            segments[discontinuity]=np.nan
            x=np.column_stack((time[:-1],time[1:],time[1:])).ravel()
            ax.plot(x,segments.ravel(),color=COLORS[g],linewidth=0.75)
            ax.scatter(time,y,s=4.5,color=COLORS[g],linewidths=0)
            ax.set(ylim=(-np.pi-0.04,np.pi+0.04),yticks=TICKS,yticklabels=TICKTEXT)
            ax.grid(alpha=0.15)
            if a==0:
                ax.set_title(group,weight='bold')
            if g==0:
                ax.set_ylabel(f'AP {ap}\nPhase (rad)')
            if a==3:
                ax.set_xlabel(f"Seconds since {cfg['time_plot_file']} start")
    save(fig,out/'phase_time_traces.png',f"{cfg['time_plot_file']} · measured P1 phases, {start:g}–{stop:g} s after file start")


def coherence_plot(out,r):
    fig,axes=plt.subplots(1,4,figsize=(10.9,3.15),sharex=True,sharey=True,layout='constrained')
    x=np.linspace(0,1,501)
    for a,ap in enumerate(APS):
        ax=axes[a]
        for g,group in enumerate(GROUPS):
            v=r[:,g,a].ravel()
            values=np.sort(v[np.isfinite(v)])
            ax.plot(x,np.searchsorted(values,x,side='right')/len(values),STYLES[g],color=COLORS[g],label=group,linewidth=1.45)
        ax.set(xlim=(0,1),ylim=(0,1),title=f'AP {ap}',xlabel='Subcarrier coherence R')
        ax.grid(alpha=0.16)
    axes[0].set_ylabel('Empirical cumulative fraction')
    axes[-1].legend(loc='upper left',frameon=False,fontsize=8)
    save(fig,out/'subcarrier_coherence_r.png','Coherence distributions pooled across files and the six element pairs')


def distance_plot(out):
    rows=read_stats(out/'distance_statistics.csv')
    upper_limit=5*np.ceil((3+max(float(row['mean_abs_circular_deg']) for row in rows
                                if row['file_id']=='ALL' and row['ap'] in APS and row['mean_abs_circular_deg']))/5)
    fig,axes=plt.subplots(2,4,figsize=(12.6,5.6),sharex=True,sharey=True,layout='constrained')
    for i,stratum in enumerate(('all','dt_gt_5s')):
        for a,ap in enumerate(APS):
            ax=axes[i,a]
            for g,group in enumerate(GROUPS):
                selected=[row for row in rows if (row['file_id'],row['stratum'],row['group'],row['ap'])==('ALL',stratum,group[:2],ap)]
                labels=[f"{float(row['distance_lower_m']):g}–{float(row['distance_upper_m']):g}" for row in selected]
                values=[float(row['mean_abs_circular_deg']) if row['mean_abs_circular_deg'] else np.nan for row in selected]
                ax.plot(range(4),values,STYLES[g],marker='o' if g!=1 else None,markersize=3.5,color=COLORS[g],label=group)
            ax.set(xticks=range(4),xticklabels=labels,ylim=(0,upper_limit))
            ax.tick_params(axis='x',labelsize=8.5)
            ax.grid(alpha=0.17)
            if i==0:
                ax.set_title(f'AP {ap}',weight='bold')
            if a==0:
                ax.set_ylabel(f"{'All neighbors' if i==0 else 'Revisits > 5 s'}\nMean |wrapped Δphase| (deg)")
            if i==1:
                ax.set_xlabel('3D UE separation (m)')
    axes[0,3].legend(frameon=False,fontsize=8,loc='upper left')
    save(fig,out/'distance_phase_change.png','Spatial separation versus phase change for within-file UE pairs')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    aps=json.loads((Path(cfg['s1_dir'])/'run01/geometry.json').read_text())['aps']
    with np.load(args.out/'phase_observations.npz',allow_pickle=False) as data:
        phase,r,xyz,number,idx,time=(data[k] for k in ('phase_rad','coherence_r','ue_xyz_m','file_number','raw_index','timestamp_s'))
    spatial_panels(args.out,xyz,number,idx,phase,aps,cfg['spatial_plot_thin_step'])
    agreement_plot(args.out)
    calibration_plot(args.out,phase,r,idx%cfg['spatial_plot_thin_step']==0)
    time_plot(args.out,time,number,phase,cfg)
    coherence_plot(args.out,r)
    distance_plot(args.out)


if __name__=='__main__':
    main()
