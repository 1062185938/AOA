"""Plot S7A diagnostics and summarize the held-out recovery limits."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np


SCORES={'product':'R_sub × R_pair','r_sub':'R_sub','r_pair':'R_pair'}
COLORS={'product':'#167c6c','r_sub':'#276da0','r_pair':'#ab5b28'}
METRICS=('projection_mae_deg','projection_p95_deg')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open('r',encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def write(path,entries):
    with path.open('w',encoding='utf-8',newline='') as file:
        table=csv.DictWriter(file,fieldnames=list(entries[0]))
        table.writeheader()
        table.writerows(entries)


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def title(state):
    return 'Measured' if state=='measured' else f'{state.removeprefix("snr")} dB'


def fmt(value,spec='.2f'):
    return '—' if value in ('',None) else format(float(value),spec)


def save(fig,path,grid=True):
    for a in fig.axes:
        if grid:
            a.grid(alpha=.2)
            a.set_axisbelow(True)
        for side in ('top','right'):
            a.spines[side].set_visible(False)
        if a.get_xscale()=='log':
            a.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    fig.savefig(path,dpi=172,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_distributions(root,cfg,data,evaluated):
    ids=data['test']
    main=list(cfg['main_conditions'])
    fig,axes=plt.subplots(2,2,figsize=(10.6,7.1),sharey=True,layout='constrained')
    colors=plt.get_cmap('viridis')(np.linspace(.12,.93,len(main)))
    for i,state in enumerate(main):
        key=data['conditions'].tolist().index(state)
        y=[data['mean_r_sub'][key,ids],data['r_pair'][key,ids],evaluated['q_error'][key],evaluated['projection_error_deg'][key]]
        for ax,values in zip(axes.flat,y):
            x=np.sort(values.ravel())
            ax.plot(x,np.arange(1,len(x)+1)/len(x),color=colors[i],lw=1.55,label=title(state))
    for ax,axis in zip(axes.flat,('AP mean R_sub','R_pair','Absolute direction cosine error','Absolute horizontal projection error (°)')):
        ax.set(xlabel=axis,ylabel='CDF')
    axes[0,0].legend(fontsize=7,loc='upper left',ncol=2)
    save(fig,root/'quality_distributions.png')


def plot_coverage(root,cfg,ordinary,curve,meta):
    fig,axes=plt.subplots(2,4,figsize=(14,6.6),sharex=True,sharey=True,layout='constrained')
    for ax,state in zip(axes.flat,cfg['main_conditions']):
        for key,name in SCORES.items():
            x=[r for r in curve if r['condition']==state and r['score']==key]
            ax.plot([float(r['ap_coverage']) for r in x],[float(r['projection_mae_deg']) for r in x],
                    color=COLORS[key],lw=1.65,label=name)
        pts=[r for r in ordinary if r['condition']==state and r['family']=='fixed_lower' and int(r['ap_observations'])]
        ax.scatter([float(r['ap_coverage']) for r in pts],[float(r['projection_mae_deg']) for r in pts],
                   color='#6b7280',marker='x',s=24,label='Lower fixed gates')
        baseline=next(r for r in ordinary if r['condition']==state and r['policy']=='U2')
        if int(baseline['ap_observations']):
            ax.scatter(float(baseline['ap_coverage']),float(baseline['projection_mae_deg']),
                       color='#17283a',marker='s',s=26,zorder=4,label='U2')
        chosen=next(r for r in ordinary if r['condition']==state and int(r['locked']))
        ax.scatter(float(chosen['ap_coverage']),float(chosen['projection_mae_deg']),
                   edgecolor='#3c2534',facecolor='none',s=68,zorder=4,label='Validation-locked')
        ax.set(title=title(state),xscale='log', xlim=(.0008,1.1),xlabel='AP observation coverage',ylabel='Projection MAE (°)')
    axes[0,0].legend(fontsize=7)
    save(fig,root/'error_coverage_curves.png')

    fig,axes=plt.subplots(2,2,figsize=(10.3,6.5),sharex=True,layout='constrained')
    for i,db in enumerate((5,0)):
        states=[c for c,r in meta['states'].items() if r['db']==db]
        primary=f'snr{db}'
        for j,key in enumerate(METRICS):
            ax=axes[i,j]
            for score in SCORES:
                series=[]
                for state in states:
                    data=[r for r in curve if r['condition']==state and r['score']==score]
                    n=np.array([float(r['ap_coverage']) for r in data])
                    e=np.array([float(r[key]) for r in data])
                    series.append(e)
                    if state==primary:
                        ax.plot(n,e,color=COLORS[score],lw=1.7,label=SCORES[score])
                limits=np.array(series)
                ax.fill_between(n,limits.min(axis=0),limits.max(axis=0),alpha=.12,color=COLORS[score])
            ax.set(title=f'{db} dB · {"MAE" if j==0 else "P95"}',
                   xscale='log',xlim=(.0008,1.1),xlabel='AP observation coverage',
                   ylabel='Projection error (°)')
    axes[0,0].legend(fontsize=8)
    save(fig,root/'low_snr_repeats.png')


def plot_spatial(root,cfg,evaluated,geo):
    centers=evaluated['cell_centers']
    width=cfg['region_size_m']
    min_records=cfg['reported_region_min_records']
    aps=np.asarray([a['center_m'][:2] for a in geo['aps']])
    xyz=evaluated['xyz'][:,:2]
    region=evaluated['cell_index']
    counts=evaluated['cell_records']
    fig,axes=plt.subplots(2,3,figsize=(11.8,7.1),layout='constrained')
    for i,state in enumerate(('snr5','snr0')):
        ci=evaluated['conditions'].tolist().index(state)
        select=evaluated['chosen'][ci]
        accurate=(select&(evaluated['projection_error_deg'][ci]<=cfg['accurate_angle_deg'])).sum(axis=1)
        for j,hit in enumerate((select.any(axis=1),accurate>=1,accurate>=2)):
            ax=axes[i,j]
            fractions=np.bincount(region,weights=hit,minlength=len(centers))/counts
            rect=[Rectangle((xy[0]-width/2,xy[1]-width/2),width,width) for xy in centers]
            collection=PatchCollection(rect,cmap='YlGnBu',edgecolor='#dfe6ee',linewidth=.5,alpha=.87)
            collection.set_array(np.ma.array(fractions,mask=counts<min_records))
            collection.set_clim(0,1)
            ax.add_collection(collection)
            ax.scatter(*xyz.T,c='#1b3145',s=.8,alpha=.31,linewidths=0)
            ax.scatter(*aps.T,c='#ad482b',s=23,marker='^',zorder=3)
            for a,(x,y) in zip('ABCD',aps):
                ax.annotate(a,(x,y),xytext=(2,3),textcoords='offset points',fontsize=7,color='#76351e')
            cell_extent=np.concatenate((centers-width/2,centers+width/2,aps))
            lo,hi=cell_extent.min(axis=0)-.5,cell_extent.max(axis=0)+.5
            ax.set(title=f'{title(state)} · '+('≥1 selected AP','≥1 accurate AP','≥2 accurate AP')[j],
                   xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='x (m)',ylabel='y (m)')
    fig.colorbar(collection,ax=axes,label='Fraction of records in a 2 m cell',shrink=.88)
    fig.suptitle('Spatial coverage of the validation-locked policies',fontsize=13)
    save(fig,root/'spatial_coverage.png',False)


def plot_ap(root,meta,table):
    by={(r['condition'],r['ap']):r for r in table if int(r['locked'])}
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.7),layout='constrained',sharey=True)
    for ax,db in zip(axes,(5,0)):
        states=[c for c,s in meta['states'].items() if s['db']==db]
        for i,state in enumerate(states):
            ax.bar(np.arange(4)+.18*(i-1.5),[float(by[state,ap]['ap_coverage']) for ap in 'ABCD'],
                   width=.17,label='Main' if i==0 else f'Independent {i}')
        ax.set(title=f'{db} dB · per AP',xticks=np.arange(4),xticklabels=list('ABCD'),ylabel='AP observation coverage')
    axes[1].legend(fontsize=8)
    save(fig,root/'per_ap_coverage.png')


def report(root,cfg,meta,data,ordinary,match,curves,distrib,spaces,regions,locked):
    by={(r['condition'],r['policy']):r for r in ordinary}
    lookup={(r['condition'],r['policy']):r for r in spaces}
    dist={(r['condition'],r['metric']):r for r in distrib if r['split']=='test' and r['ap']=='all'}
    selected=[r for r in ordinary if int(r['locked'])]
    best={(r['condition'],r['policy']):r for r in selected}
    text=['# S7A · 低 SNR 方向观测恢复','',
          '本实验固定 Local 预处理与 M2 六对等权融合，仅比较 AP 方向观测的筛选方式。'
          '沿用 S6-C 的 16,681 条 stride5 记录，训练、验证、测试分别为 10,676、2,669、3,336 条。'
          '原场景、AP、同包配对、128 个有效子载波和方向估计器保持一致。全程为离线统计。','',
          '## 噪声与筛选协议','',
          f"- 实测和 15、10、5、0 dB 主条件直接复用 S6-C。8、6、3 dB 使用同一主随机种子 "
          f"{meta['states']['snr8']['noise_seed']} 重放。dB 表示每条记录、每个 AP 的带内 CSI 平均功率与新增噪声期望功率的比值。"
          f"实测原噪声保留。5 dB 和 0 dB 额外使用三个独立随机实现 {'、'.join(map(str,cfg['independent_seeds']))}。",
          '- U2 固定使用 AP 平均 R_sub ≥ 0.90、R_pair ≥ 0.80。降低固定门限的候选来自主 5 dB 和 0 dB 的训练观测池，'
          '对两个指标分别取预定分位并限制在 U2 阈值以下。两项门限在所有档共用。',
          '- 排序分数分别为 R_sub × R_pair、R_sub、R_pair。对每档用主实现的训练观测校准前 1%、5%、10%、20%、30% 的分数下限，'
          '冻结后应用于验证、测试及同档独立噪声。相同覆盖率图另外做精确 Top-K 的离线对照，'
          '选同样数量的 AP 并计算误差，排序和并列处理只看 CSI 分数及原记录顺序。',
          f"- 各档在验证集筛出至少 {cfg['validation_min_observations']} 个 AP 观测且水平投影角 MAE ≤ "
          f"{cfg['validation_max_angle_mae_deg']}°、P95 ≤ {cfg['validation_max_angle_p95_deg']}° 的候选，"
          '依次优先更多双 AP 记录、更多单 AP 记录和更高 AP 覆盖率。若无候选达到该误差条件，则记录验证 MAE 最低的候选并标注。'
          '独立噪声使用已经锁定的主实现方案。',
          f"- UE 坐标只用于离线方向误差和空间评价。以 AP 到 UE 的三维方向在阵列水平轴上的投影作为方向余弦参考，"
          f"水平投影角为方向余弦的反正弦。AP 观测覆盖率的分母为记录数 × 4。有效 AP 指通过该方案的观测，"
          f"准确 AP 指通过且投影误差 ≤ {cfg['accurate_angle_deg']}°。"
          f"空间指标采用原坐标系 2 m 网格，统计至少 {cfg['reported_region_min_records']} 条测试记录的区域。"
          f"达到覆盖参考的区域指至少 {cfg['region_coverage_reference']:.0%} 记录有一个准确 AP。", '',
          '## 原始分布与锁定方案','',
          '| 条件 | R_sub 中位数 | R_pair 中位数 | 全量投影 MAE / P95 | U2 AP 覆盖 | 锁定方案 | 锁定 AP 覆盖 |',
          '| --- | ---: | ---: | ---: | ---: | --- | ---: |']
    for c in cfg['main_conditions']:
        plain,u2=by[c,'ALL'],by[c,'U2']
        pick=locked[c]
        r=best[c,pick['policy']]
        suffix='' if pick['meets_accuracy'] else '（验证误差条件未全部满足）'
        text.append(f"| {title(c)} | {fmt(dist[c,'R_sub']['median'],'.3f')} | {fmt(dist[c,'R_pair']['median'],'.3f')} | "
                    f"{fmt(plain['projection_mae_deg'])}° / {fmt(plain['projection_p95_deg'])}° | "
                    f"{fmt(u2['ap_coverage'],'.2%')} | {pick['policy']}{suffix} | {fmt(r['ap_coverage'],'.2%')} |")
    test=data['test']
    conditions=data['conditions'].tolist()
    phase_gates=meta['q1_phase_thresholds']
    phase_pass={}
    for c in ('snr5','snr0'):
        ci=conditions.index(c)
        phase_pass[c]=[(data[k][ci,test]>=g).mean() for k,g in zip(('mean_r_sub','r_pair'),phase_gates)]
    text.extend(['',f"单独看两项 U2 条件，5 dB 的 R_sub、R_pair 通过率分别为 {phase_pass['snr5'][0]:.2%}、"
                    f"{phase_pass['snr5'][1]:.2%}，0 dB 分别为 {phase_pass['snr0'][0]:.2%}、{phase_pass['snr0'][1]:.2%}。"])
    text.extend(['','## 5 dB 和 0 dB 的恢复与复核','',
                 '| 条件 | 锁定方案 | 余弦 MAE | 投影 MAE / P95 | AP 覆盖 | ≥1 / ≥2 有效 AP 记录 | ≥1 / ≥2 准确 AP 记录 | 达到空间覆盖参考 |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    low=[]
    for db in (5,0):
        for c,s in meta['states'].items():
            if s['db']!=db:
                continue
            pick=locked[f'snr{db}']['policy']
            r=best[c,pick]
            spatial=lookup[c,pick]
            low.append(dict(condition=c,noise_db=db,noise_seed=s['noise_seed'],policy=pick,
                            **{k:r[k] for k in ('q_mae','projection_mae_deg','projection_p95_deg',
                                                'ap_coverage','record_ge1_ratio','record_ge2_ratio',
                                                'record_accurate_ge1_ratio','record_accurate_ge2_ratio')},
                            **{k:spatial[k] for k in ('populated_cells','cells_accurate_ge_reference','cells_with_two_accurate')}))
            variant='主实现' if s['family']=='main' else f"独立 {s['noise_seed']}"
            text.append(f"| {db} dB {variant} | {pick} | {fmt(r['q_mae'],'.3f')} | "
                        f"{fmt(r['projection_mae_deg'])}° / {fmt(r['projection_p95_deg'])}° | {fmt(r['ap_coverage'],'.2%')} | "
                        f"{fmt(r['record_ge1_ratio'],'.2%')} / {fmt(r['record_ge2_ratio'],'.2%')} | "
                        f"{fmt(r['record_accurate_ge1_ratio'],'.2%')} / {fmt(r['record_accurate_ge2_ratio'],'.2%')} | "
                        f"{spatial['cells_accurate_ge_reference']} / {spatial['populated_cells']} |")
    write(root/'low_snr_recovery_summary.csv',low)
    text.extend(['',
                 '## 相同覆盖率的方向误差','',
                 '下表用主噪声实现，以相同 AP 观测数取三种分数的精确 Top-K。每格为水平投影角 MAE / P95。'
                 '固定门限点与三种分数在相同观测数下的对照另存 CSV。','',
                 '| 条件 | AP 覆盖目标 | R_sub × R_pair | R_sub | R_pair |',
                 '| --- | ---: | ---: | ---: | ---: |'])
    curve_by={(r['condition'],float(r['target_fraction']),r['score']):r for r in curves}
    for c in ('snr5','snr0'):
        for p in cfg['rank_fractions']:
            cells=[]
            for s in SCORES:
                r=curve_by[c,p,s]
                cells.append(f"{fmt(r['projection_mae_deg'])}° / {fmt(r['projection_p95_deg'])}°")
            text.append(f"| {title(c)} | {p:.0%} | {' | '.join(cells)} |")
    text.extend(['','### 与锁定固定门限等覆盖比较','',
                 '| 条件 | 方法 | AP 覆盖 | 投影 MAE / P95 | ≥2 准确 AP 记录 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for c in ('snr5','snr0'):
        policy=locked[c]['policy']
        for r in match:
            if r['condition']==c and r['fixed_policy']==policy and r['method'] in (policy,'product'):
                text.append(f"| {title(c)} | {SCORES.get(r['method'],policy)} | {fmt(r['ap_coverage'],'.2%')} | "
                            f"{fmt(r['projection_mae_deg'])}° / {fmt(r['projection_p95_deg'])}° | "
                            f"{fmt(r['record_accurate_ge2_ratio'],'.2%')} |")
    text.extend(['','## 结论与稳定性',''])
    for db in (5,0):
        checks=[v for v in low if v['noise_db']==db]
        mae=[float(r['projection_mae_deg']) for r in checks]
        p95=[float(r['projection_p95_deg']) for r in checks]
        two=[float(r['record_accurate_ge2_ratio']) for r in checks]
        relevant=[r for r in regions if r['condition'] in {v['condition'] for v in checks}
                  and int(r['locked']) and int(r['records'])>=cfg['reported_region_min_records']]
        min_one=min(float(r['record_accurate_ge1_ratio']) for r in relevant)
        min_two=min(float(r['record_accurate_ge2_ratio']) for r in relevant)
        nreg=int(checks[0]['populated_cells'])
        text.append(f"- **{db} dB** 锁定方案 {checks[0]['policy']} 的投影角 MAE 在 {min(mae):.2f}°–{max(mae):.2f}°，"
                    f"P95 在 {min(p95):.2f}°–{max(p95):.2f}°。至少两个准确 AP 的记录占 "
                    f"{min(two):.2%}–{max(two):.2%}。在 {nreg} 个纳入空间统计的区域和四种噪声实现中，"
                    f"至少有一个准确 AP 的记录比例最低为 {min_one:.2%}，至少两个的比例最低为 {min_two:.2%}。")
    low_states=[c for c,s in meta['states'].items() if s['db'] in (5,0)]
    rank_cases=[(c,p) for c in low_states for p in cfg['rank_fractions']]
    wins=0
    for c,p in rank_cases:
        product=curve_by[c,p,'product']
        wins+=all(float(product[m])<float(curve_by[c,p,s][m]) for m in METRICS for s in ('r_sub','r_pair'))
    text.extend([
        f"- 在 5 dB、0 dB 的 {len(rank_cases)} 个同覆盖率排序对照中，乘积分数有 {wins} 个同时取得最低 MAE 和 P95。"
        "排序前 30% 以内适合提取高精度子集。较低固定门限的锁定方案同时保留了更多有两条方向观测的记录。",
        f"- 5 dB 与 0 dB 均有空间分布较广的可用方向观测，原 U2 在这两档丢弃了所有观测。"
        f"两档采用各自通过验证的门限。同用 L50 时，AP 覆盖率从 5 dB 的 {float(by['snr5','L50']['ap_coverage']):.2%}"
        f"降至 0 dB 的 {float(by['snr0','L50']['ap_coverage']):.2%}，0 dB 锁定方案的较高覆盖来自放宽门限。"
    ])
    text.extend(['',
                 '独立复核在同一批采集记录上改变复高斯噪声实现。结论适用于本场景的加噪协议与方向观测，'
                 '门限方案按已知噪声档锁定。未知噪声水平下的在线选档与最终定位精度仍待验证。','',
                 '[训练门限](train_cutoffs.json) · [验证选择](validation_policies.csv) · [锁定方案](locked_plan.json) · '
                 '[测试统计](test_summary.csv) · [方向和质量分布](distributions.csv) · [各 AP 覆盖](test_by_ap.csv) · '
                 '[空间分区](test_regions.csv) · [同覆盖率固定门限对比](matched_coverage.csv)', '',
                 '[分布 CDF](quality_distributions.png) · [误差–覆盖率曲线](error_coverage_curves.png) · '
                 '[低 SNR 独立噪声范围](low_snr_repeats.png) · [空间覆盖图](spatial_coverage.png) · [AP 覆盖图](per_ap_coverage.png)', ''])
    (root/'S7A_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    cfg=read('config.json')
    root=Path(cfg['output'])
    meta=read(root/'preparation.json')
    analysis=read(root/'analysis_complete.json')
    assert analysis['models_trained']==0 and not analysis['test_used_to_select_cutoffs_or_policies']
    locked=read(root/'locked_plan.json')
    data=arrays(root/'direction_observations.npz')
    evaluation=arrays(root/'locked_test_observations.npz')
    ordinary,ap,match,curve,dist,space,regions=[rows(root/f'{name}.csv') for name in
        ('test_summary','test_by_ap','matched_coverage','risk_coverage','distributions','spatial_summary','test_regions')]
    s6c=read(Path(cfg['s6c_dir'])/'config.json')
    geo=read(Path(read(Path(s6c['source'])/'config.json')['s1_dir'])/'geometry.json')
    plot_distributions(root,cfg,data,evaluation)
    plot_coverage(root,cfg,ordinary,curve,meta)
    plot_spatial(root,cfg,evaluation,geo)
    plot_ap(root,meta,ap)
    report(root,cfg,meta,data,ordinary,match,curve,dist,space,regions,locked)
    print('Saved S7A report and five figures',flush=True)


if __name__=='__main__':
    main()
