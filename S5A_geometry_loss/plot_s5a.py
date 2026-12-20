"""Plot the completed S5-A scan and its CSI-selected fine-grid examples."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from geometry_loss import Geometry
from stats_s5a import read_npz


NAMES={
    'G1':'Horizontal cosine, all APs', 'G2':'Horizontal cosine, screened',
    'G3':'Two-axis cosine, screened', 'G4':'Horizontal phase, all APs',
    'G5':'Horizontal phase, screened', 'G6':'Two-axis phase, screened',
    'G7':'Oracle · true direction', 'G5_exact':'G5 · exact path lengths',
    'G6_exact':'G6 · exact path lengths',
}
COLORS=['#0072B2','#56B4E9','#009E73','#D55E00','#CC79A7','#7A5700','#444444']
EXAMPLE_TITLES={
    'one_horizontal':'One screened horizontal AP',
    'multiple_horizontal':'Multiple screened horizontal APs',
    'dual_axis':'Both axes represented', 'only_vertical':'Only vertical observations qualify',
    'endfire_flag':'Horizontal endfire sign-change flag',
}
STATUS={'–':'#767d87','H':'#136da4','V':'#9b3c83','HV':'#0f7d55'}
NORM=Normalize(-5,0)


def heat_panel(ax, group, index, hdata, scan, g, bounds):
    j=list(hdata['groups']).index(group)
    record=hdata['stride5_indices'][index]
    truth=scan['truth_xy'][record]
    cells=hdata['grid']
    loss=hdata['loss'][index,j]
    xlim,ylim=bounds
    if np.isfinite(loss).any():
        k=loss.argmin()
        delta=(loss-loss[k]).reshape(hdata['grid_shape'])
        gx=cells[:,0].reshape(hdata['grid_shape'])
        gy=cells[:,1].reshape(hdata['grid_shape'])
        ax.imshow(np.log10(np.maximum(delta,1e-5)),extent=[*xlim,*ylim],origin='lower',
                  cmap='cividis',norm=NORM,interpolation='nearest')
        if delta.max()>=.01:
            ax.contour(gx,gy,delta,levels=[.01],colors=['white'],linewidths=.9)
        ax.scatter(*cells[k],marker='x',s=65,color='#ff6380',linewidth=2.1,zorder=6)
    else:
        ax.set_facecolor('#f0f2f4')
        ax.text(.5,.48,'No qualifying observations',ha='center',va='center',transform=ax.transAxes,fontsize=10)
    ax.scatter(*truth,marker='*',s=115,c='#fff3d5',edgecolors='#17191c',linewidth=.85,zorder=7)
    h,v=scan['weight_h'][j,record],scan['weight_v'][j,record]
    for k,xy in enumerate(g.center[:,:2]):
        name=('H' if h[k] else '')+('V' if v[k] else '') or '–'
        color=STATUS[name]
        ax.quiver(*xy,*g.front[k,:2],angles='xy',scale_units='xy',scale=.6,color=color,edgecolor='white',linewidth=.35,zorder=5)
        ax.scatter(*xy,s=32,c=color,edgecolors='white',linewidth=.55,zorder=5)
        label_offset=(4,-13) if g.front[k,1]>0.15 else (4,6)
        ax.annotate(f'AP {g.ap_names[k]} {name}',xy,xytext=label_offset,textcoords='offset points',color=color,fontsize=8,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.92,pad=1),zorder=8)
    ax.set(xlim=xlim,ylim=ylim,aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f'{group}  {NAMES[group]}')


def draw_heat(path,cases,title,hdata,scan,g,bounds):
    cols=3 if len(cases)>2 else 2
    rows=(len(cases)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4.7*cols,4.02*rows+1.0),squeeze=False)
    for ax,(i,group) in zip(axes.ravel(),cases):
        heat_panel(ax,group,i,hdata,scan,g,bounds)
        if len({idx for idx,_ in cases})>1:
            ax.set_title(f'{group} · stride5 #{hdata["stride5_indices"][i]}\n{EXAMPLE_TITLES[str(hdata["examples"][i])]}')
    for ax in axes.ravel()[len(cases):]:
        ax.set_visible(False)
    fig.suptitle(title,fontsize=15,fontweight='semibold')
    fig.subplots_adjust(left=.065,right=.99,bottom=.15,top=.9,hspace=.42,wspace=.24)
    color=fig.colorbar(ScalarMappable(norm=NORM,cmap='cividis'),cax=fig.add_axes([.25,.055,.48,.025]),orientation='horizontal')
    color.set_label('log₁₀(max(L − Lmin, 10⁻⁵))   ·   white contour ΔL = 0.01')
    fig.legend(handles=[Line2D([],[],marker='*',color='none',markerfacecolor='#fff3d5',markeredgecolor='#17191c',markersize=11,label='UE reference'),
                        Line2D([],[],marker='x',color='#ff6380',linewidth=0,markersize=8,label='Fine-grid minimum')],
               loc='lower right',bbox_to_anchor=(.99,.02),frameon=False)
    fig.savefig(path,dpi=160,facecolor='white',bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def ecdf(ax,values,label,color):
    sorted_values=np.sort(values[np.isfinite(values)])
    if len(sorted_values):
        ax.step(sorted_values,np.arange(1,len(sorted_values)+1)/len(sorted_values),where='post',label=label,color=color,linewidth=1.55)


def summary_plots(out,scan,obs,sensitivity):
    test=obs['stride5_s3_split']==2
    all_groups=np.isfinite(scan['position_error_m'][:6]).all(axis=0)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True,layout='constrained')
    for ax,mask,title in zip(axes,(test,test&all_groups),(f'Available estimates · test N={test.sum():,}',
                                                        f'Common valid test records · N={(test&all_groups).sum():,}')):
        for k,(group,color) in enumerate(zip(scan['groups'],COLORS)):
            x=scan['position_error_m'][k,mask]
            label=f'{group}'+(' (oracle)' if group=='G7' else '')+f' · {np.isfinite(x).mean():.1%}'
            ecdf(ax,x,label,color)
        ax.set(xlabel='Grid positioning error (m)',title=title,ylim=(0,1.02))
        ax.grid(alpha=.22)
        ax.legend(loc='lower right',frameon=False,fontsize=9)
    axes[0].set_ylabel('Cumulative fraction of estimates')
    fig.savefig(out/'position_error_cdf.png',dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True,layout='constrained')
    for k,(group,color) in enumerate(zip(scan['groups'],COLORS)):
        label=f'{group}'+(' (oracle)' if group=='G7' else '')
        ecdf(axes[0],scan['truth_percentile'][k,test],label,color)
        ecdf(axes[1],scan['low_area_m2'][k,test],label,color)
    axes[0].set(xlabel='Grid fraction scoring at least as well as true XY (%)',title='True position loss percentile',xscale='symlog',xlim=(0,100))
    axes[1].set(xlabel='Area within ΔL = 0.01 of the minimum (m²)',title='Low-loss area',xscale='log')
    axes[0].set_ylabel('Cumulative fraction of valid test records')
    for ax in axes:
        ax.grid(alpha=.22)
        ax.legend(loc='lower right',frameon=False,fontsize=9)
    fig.savefig(out/'truth_rank_and_low_area.png',dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.4,4.3),layout='constrained')
    order=np.argsort(sensitivity['height_m'])
    height=sensitivity['height_m'][order]
    for k,(group,color) in enumerate(zip(sensitivity['groups'],COLORS)):
        errors=sensitivity['position_error_m'][order,k][:,test]
        label=f'{group}'+(' (oracle)' if group=='G7' else '')
        axes[0].plot(height,np.nanmean(errors,axis=1),'o-',color=color,label=label)
        axes[1].plot(height,np.nanpercentile(errors,95,axis=1),'o-',color=color,label=label)
    for ax,label in zip(axes,['Test MAE (m)','Test P95 (m)']):
        ax.set(xlabel='Assumed fixed UE height (m)',ylabel=label,xticks=height)
        ax.grid(alpha=.22)
        ax.legend(ncol=2,frameon=False,fontsize=8,loc='center left')
    fig.savefig(out/'height_sensitivity.png',dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    data=args.out
    out=data/'figures'
    out.mkdir(exist_ok=True)
    obs=read_npz(data/'observations.npz')
    scan=read_npz(data/'per_record_grid.npz')
    hdata=read_npz(data/'heatmaps.npz')
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    spec=json.loads(args.config.with_name('geometry_s1_snapshot.json').read_text())
    g=Geometry(spec,obs['frequency_hz'],cfg['epsilon'])
    bounds=json.loads((data/'grid_definition.json').read_text())['grid_bounds_m']
    tags={str(tag):i for i,tag in enumerate(hdata['examples'])}
    for tag,i in tags.items():
        title=f'{EXAMPLE_TITLES[tag]} · stride5 #{hdata["stride5_indices"][i]}, z₀ = {cfg["height_m"]:.2f} m'
        draw_heat(out/f'heat_{tag}.png',[(i,group) for group in hdata['groups']],title,hdata,scan,g,bounds)
    if 'one_horizontal' in tags and 'multiple_horizontal' in tags:
        draw_heat(out/'single_vs_multi_ap.png',[(tags[tag],'G2') for tag in ('one_horizontal','multiple_horizontal')],
                  'One AP and multiple APs · screened horizontal direction cosine',hdata,scan,g,bounds)
    if 'dual_axis' in tags:
        i=tags['dual_axis']
        draw_heat(out/'horizontal_vs_two_axes.png',[(i,'G2'),(i,'G3')],
                  f'Adding the vertical axis · stride5 #{hdata["stride5_indices"][i]}',hdata,scan,g,bounds)
    chosen=tags.get('endfire_flag',tags.get('dual_axis'))
    if chosen is not None:
        draw_heat(out/'cosine_vs_circular.png',[(chosen,k) for k in ('G2','G5','G5_exact')],
                  f'Direction cosine and circular phase · stride5 #{hdata["stride5_indices"][chosen]}',hdata,scan,g,bounds)
    summary_plots(out,scan,obs,read_npz(data/'height_sensitivity.npz'))
    print(f'Wrote {len(list(out.glob("*.png")))} figures',flush=True)


if __name__=='__main__':
    main()
