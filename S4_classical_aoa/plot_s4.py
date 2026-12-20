"""Plot S4 projection, full-direction and quality comparisons on saved results."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_s4 import direction_errors, project


BLUE='#146a8c'
TEAL='#128678'
ORANGE='#a55830'
GRAY='#6e7d8c'


def save(fig,out,title):
    fig.suptitle(title,weight='bold')
    fig.savefig(out,dpi=160,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def cdf(ax, errors, limit, color, label=None, style='-', alpha=1):
    x=np.linspace(0,limit,451)
    v=np.sort(np.abs(errors[np.isfinite(errors)]))
    if len(v):
        ax.plot(x,np.searchsorted(v,x,side='right')/len(v),style,color=color,label=label,alpha=alpha,linewidth=1.4)


def projections(out,d,ref):
    test=d['stride5_s3_split']==2
    planar=project(ref['truth_u_h'])
    vertical=project(ref['truth_u_v'])
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout='constrained')
    for ax,qual,caption in [(axes[0],test[:,None]&np.ones_like(ref['s3_horizontal']),'Horizontal · all test APs'),
                            (axes[1],test[:,None]&ref['s3_horizontal'],'Horizontal · S3 gate')]:
        for i in range(6):
            cdf(ax,(project(d['m1_u_h'][...,i])-planar)[qual],110,GRAY,'M1 fixed P1–P6' if i==0 else None,alpha=.56)
        for i,color in enumerate((ORANGE,BLUE)):
            cdf(ax,(project(d['m2_u_h'][...,i])-planar)[qual],110,color,('M2 equal','M2 R-weighted')[i],style='--' if i==0 else '-')
        cdf(ax,(project(d['m3_u_h'])-planar)[qual],110,TEAL,'M3 joint',style=':')
        ax.set(title=caption,xlabel='Absolute projection-angle error (deg)')
        ax.legend(frameon=False,loc='lower right',fontsize=8)
    ax=axes[2]
    for qual,name,color in [('all','M3 all',GRAY),('s3_horizontal','M3 S3 gate',BLUE),('validated_hv','M3 vertical gate',TEAL)]:
        mask=test[:,None] if qual=='all' else test[:,None]&ref[qual]
        mask=np.broadcast_to(mask,vertical.shape)
        cdf(ax,(project(d['m3_u_v'])-vertical)[mask],80,color,name)
    cdf(ax,vertical[test],80,ORANGE,'Zero vertical',style='--')
    ax.set(title='Vertical · original test',xlabel='Absolute projection-angle error (deg)')
    ax.legend(frameon=False,loc='lower right',fontsize=8)
    for ax in axes:
        ax.set_ylim(0,1)
        ax.grid(alpha=.16)
    axes[0].set_ylabel('Empirical cumulative fraction')
    save(fig,out/'projection_errors_cdf.png','Horizontal and vertical projection-angle errors · original test')


def full_direction(out,d,ref,table):
    test=d['stride5_s3_split']==2
    angles=direction_errors(d['m3_front_xyz'],ref['truth_direction_xyz'])
    fig,axes=plt.subplots(1,3,figsize=(12.9,4),layout='constrained')
    for ax,key,title in [(axes[0],'direction_3d_deg','3D direction'),(axes[1],'global_azimuth_deg','Global azimuth')]:
        for name,label,color in [('all','All',GRAY),('s3_horizontal','S3 gate',BLUE),('validated_hv','S3 + vertical gate',TEAL)]:
            mask=test[:,None] if name=='all' else test[:,None]&ref[name]
            cdf(ax,angles[key][np.broadcast_to(mask,angles[key].shape)],110,color,label)
        ax.set(title=title,xlabel='Absolute angular error (deg)',ylim=(0,1),ylabel='Empirical cumulative fraction')
        ax.legend(frameon=False,loc='lower right',fontsize=8)
        ax.grid(alpha=.16)
    ax=axes[2]
    reads=[row for row in table if row['scope']=='test']
    assert [row['quality'] for row in reads]==['all','S3_horizontal','validated_HV']
    bottom=np.zeros(len(reads))
    for n,color in enumerate(('#dee5ea','#b4c8d0','#71a9b5','#397f95','#175571')):
        part=np.array([100*float(row[f'fraction_{n}_ap']) for row in reads])
        ax.bar(range(len(reads)),part,bottom=bottom,width=.7,color=color,label=f'{n} AP')
        bottom+=part
    ax.set(xticks=range(3),xticklabels=['All','S3 gate','S3 + vertical'],ylim=(0,100),ylabel='Records (%)',title='Qualified AP count')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.28),ncols=3,fontsize=8)
    save(fig,out/'global_direction_and_coverage.png','M3 conditional front-branch accuracy and AP coverage')


def quality(out,table):
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.8),layout='constrained',sharey=True)
    for ax,key,title in zip(axes,('mean_r_sub','r_pair','snr'),('Mean subcarrier coherence','Within-axis pair coherence','Axis SNR (recorded scale)')):
        for axis,color in [('h',BLUE),('v',ORANGE)]:
            selected=[row for row in table if row['feature']==f'{axis}_{key}']
            x=np.arange(len(selected))
            y=[float(row['mae']) if row['mae'] else np.nan for row in selected]
            ax.plot(x,y,'-o',markersize=3.8,color=color,label='Horizontal' if axis=='h' else 'Vertical')
        labels=[f"{float(row['lower']):g}–{min(1,float(row['upper'])) if key!='snr' else float(row['upper']):g}"
                .replace('-inf','−∞').replace('inf','∞') for row in selected]
        ax.set(xticks=x,xticklabels=labels,xlabel=title)
        ax.tick_params(axis='x',labelrotation=38,labelsize=8)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Projected-angle MAE (deg)')
    axes[2].legend(frameon=False)
    save(fig,out/'axis_quality_relationship.png','Quality indicators and direction error · all cf02–cf04 records')


def cosine_scatter(out,d,ref,stride):
    test=(d['stride5_s3_split']==2)&(d['raw_index']%stride==0)
    fig,axes=plt.subplots(2,4,figsize=(11.7,6.1),layout='constrained',sharex=True,sharey=True)
    for i,axis in enumerate(('h','v')):
        for a,ap in enumerate('ABCD'):
            ax=axes[i,a]
            t=ref[f'truth_u_{axis}'][test,a]
            y=d[f'm3_u_{axis}'][test,a]
            selected=ref['validated_hv'][test,a]
            ax.scatter(t[~selected],y[~selected],s=7,alpha=.42,color=GRAY,linewidths=0,label='Rejected' if a==0 else None)
            ax.scatter(t[selected],y[selected],s=8,alpha=.70,color=TEAL,linewidths=0,label='Selected' if a==0 else None)
            ax.plot([-1,1],[-1,1],'--',linewidth=.64,color='#36404a')
            ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal',xticks=[-1,-.5,0,.5,1],yticks=[-1,-.5,0,.5,1])
            ax.grid(alpha=.15)
            if i==0:
                ax.set_title(f'AP {ap}',weight='bold')
            if a==0:
                ax.set_ylabel(('Horizontal' if i==0 else 'Vertical')+' estimated cosine')
            if i==1:
                ax.set_xlabel('Geometry reference')
    axes[0,0].legend(loc='lower right',frameon=False,fontsize=7)
    save(fig,out/'direction_cosine_scatter.png','M3 direction cosine against geometry · test display subset')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--figure-stride',type=int,default=9)
    args=parser.parse_args()
    with np.load(args.out/'aoa_estimates.npz',allow_pickle=False) as p:
        d={key:p[key] for key in ('stride5_s3_split','raw_index','m1_u_h','m2_u_h','m3_u_h','m3_u_v','m3_front_xyz')}
    with np.load(args.out/'evaluation_reference_and_masks.npz',allow_pickle=False) as p:
        ref={key:p[key] for key in ('truth_u_h','truth_u_v','truth_direction_xyz','s3_horizontal','validated_hv')}
    with (args.out/'ap_coverage.csv').open() as p:
        coverage=list(csv.DictReader(p))
    with (args.out/'axis_quality_bins.csv').open() as p:
        table=list(csv.DictReader(p))
    projections(args.out,d,ref)
    full_direction(args.out,d,ref,coverage)
    quality(args.out,table)
    cosine_scatter(args.out,d,ref,args.figure_stride)


if __name__=='__main__':
    main()
