"""Audit paired results and link the homogeneous and mixed-condition analyses."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from prepare_s7b2 import BASE, HERE, csv_write, read_json, read_npz, write_json
from evaluate_s7b1 import csv_rows


def main():
    cfg=read_json(HERE/'config.json')
    root=HERE/cfg['output']
    classic=root/'homogeneous'
    mixed=cfg['conditions']
    levels=cfg['levels']
    states=[*mixed,*levels]
    names=['混合 SNR','各 AP 独立','实测','15 dB','10 dB','5 dB','0 dB']
    methods=list(read_json(root/'selection.json')['formal'])
    assert len(methods)==6 and read_json(classic/'selection.json')['formal']==read_json(root/'selection.json')['formal']
    def both(file):
        return csv_rows(root/file)+csv_rows(classic/file)
    def write(name,rows):
        csv_write(root/name,rows)
    rows=both('per_seed_metrics.csv')
    keys={(r['state'],r['method'],int(r['seed'])) for r in rows}
    assert len(rows)==len(keys)==420
    assert keys=={(s,m,z) for s in states for m in methods for z in cfg['formal_seeds']}
    assert all(np.isfinite(float(r[k])) for r in rows for k in ('MDE','P95','TW','CT','KS','RD'))
    assert not any(read_json(p/'selection.json')['test_used'] for p in [root,classic])
    assert sum(x['source']=='audited_S7B1' for x in rows)==100
    summary={(r['state'],r['method']):r for r in both('summary.csv')}
    coverage={(r['state'],r['method']):r for r in both('coverage.csv') if r['split']=='test'}
    comparisons=both('paired_summary.csv')
    cells=both('spatial_coverage.csv')
    grids=[]
    for s in states:
        for m in methods:
            c=[r for r in cells if r['state']==s and r['method']==m and int(r['records'])>=cfg['region_min_records']]
            assert sum(int(r['records']) for r in cells if r['state']==s and r['method']==m)==3336
            grids.append(dict(state=s,method=m,eligible_cells=len(c),
                              covered_cells=sum(float(r['accurate_ge2'])>=.2 for r in c),
                              min_accurate_ge2=float(min(float(r['accurate_ge2']) for r in c))))
    write('all_scenarios.csv',[dict(**r,**{k:v for k,v in coverage[key].items() if k not in r and k!='split'})
                               for key,r in summary.items()])
    write('spatial_summary.csv',grids)
    write('all_paired_summary.csv',comparisons)
    source=read_npz(root/'inputs/reference_noise_assignments.npz')['level_index']
    ids=read_npz(root/'split_indices.npz')['test']
    truth=np.load(Path(read_json(BASE/'config.json')['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    detail=[]
    for r in rows:
        state=r['state']
        with np.load(r['prediction'],allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred['index'],ids)
            e=np.linalg.norm(pred['xy']-truth,axis=1)
        assert np.isclose(e.mean(),float(r['MDE'])) and np.isclose(np.percentile(e,95),float(r['P95']))
        if state not in mixed:
            continue
        code=source[mixed.index(state),ids]
        if state==mixed[0]:
            groups={s:code[:,0]==i for i,s in enumerate(levels)}
        else:
            low=np.isin(code,[levels.index('snr5'),levels.index('snr0')]).sum(axis=1)
            groups={f'low_AP_{j}':low==j for j in range(5)}
        assert sum(mask.sum() for mask in groups.values())==len(ids)
        for g,mask in groups.items():
            part=e[mask]
            detail.append(dict(state=state,method=r['method'],seed=r['seed'],group=g,records=len(part),
                               MDE=float(part.mean()),P95=float(np.percentile(part,95))))
    write('noise_subgroups_per_seed.csv',detail)
    subgroups={}
    for key in dict.fromkeys((r['state'],r['method'],r['group']) for r in detail):
        a=[r for r in detail if (r['state'],r['method'],r['group'])==key]
        d=dict(zip(('state','method','group'),key),records=a[0]['records'])
        for metric in ('MDE','P95'):
            vals=[r[metric] for r in a]
            d[metric]=float(np.mean(vals))
            d[metric+'_sd']=float(np.std(vals,ddof=1))
        subgroups[key]=d
    write('noise_subgroups.csv',list(subgroups.values()))
    paired=both('paired_deltas.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    for i,m in enumerate(['Adaptive','Adaptive-Floor']):
        for j,ref in enumerate(['Uniform','Top50']):
            ax=axes[i,j]
            ax.axvline(0,c='#2e3946',lw=1)
            ax.axvline(-3,c='#b67036',lw=1,ls='--')
            for n,s in enumerate(states):
                x=np.array([float(r['delta_MDE'])*100 for r in paired if r['state']==s and r['method']==m and r['reference']==ref])
                assert len(x)==10
                y=n+.15*np.linspace(-1,1,len(x))
                col='#2263a0' if n<2 else '#168172'
                ax.scatter(x,y,color=col,s=13,alpha=.53)
                ax.scatter(x.mean(),n,marker='D',color='#222a31',s=20,zorder=3)
                if s=='snr0' and ref=='Top50':
                    ax.text(.01,n,'0 dB: {:.1f} cm'.format(x.mean()),transform=ax.get_yaxis_transform(),fontsize=8)
            ax.set(yticks=range(7),yticklabels=['Mixed','AP independent','Measured','15 dB','10 dB','5 dB','0 dB'],
                   xlim=(-7,5),xlabel='Paired MDE change (cm)',title=f'{m} vs {ref}')
            ax.invert_yaxis()
            ax.grid(axis='x',alpha=.22)
    fig.suptitle('Paired seeds · negative favors adaptive · diamonds mark means')
    fig.savefig(root/'paired_effects.png',dpi=155,bbox_inches='tight')
    plt.close(fig)
    path=root/'S7B2_REPORT.md'
    body=path.read_text(encoding='utf-8').split('## 两种混合条件的实验设置')[-1].split('\n',1)[1]
    intro=['# S7-B2 无已知 SNR 的方向观测筛选','',
           '## 主要结论','',
           '自适应筛选恢复了低质量条件下的方向监督。统一宽松固定门限在两种混合训练下已能达到相近定位精度。'
           '自适应加下限相对统一门限的平均 MDE 改善在两组中均小于 4 mm，'
           '相对 Top 50% 的改善约 16 mm 和 6 mm。两种自适应方法与两个主要对照的八项混合场景配对比较均未达到预设的实际收益标准。','',
           '自适应的主要收益是空间覆盖。在两个混合条件下，至少两个选中 AP 的水平投影角误差都在 10° 以内的记录比例，'
           '统一门限为 58.8% 和 59.1%，自适应加下限为 79.9% 和 82.4%，纯自适应为 81.8% 和 83.5%。'
           '两种自适应方案保留率均高于 Top 50%，覆盖差异同时含有保留数量和筛选规则的影响。','',
           '同档 0 dB 是明显例外。固定 Top 50% 的全局分数线只保留 1.9% 观测，出现 5/10 次镜像。纯自适应保留 58.5%，'
           'MDE 为 0.858 m，十个种子均优于统一门限 0.881 m，平均收益为 2.3 cm。它相对 Top 50% 的收益达到预设标准。'
           '5 dB 下统一固定门限略优于两种自适应方法。','',
           '## 冻结参数与比较范围','',
           '主实验的门限在两种混合条件上统一选择。统一宽松门限为 R_sub ≥ 0.371935 且 R_pair ≥ 0.732842。'
           'Top 50% 的训练集乘积分数切点为 0.465988。自适应方案用每条记录四个 AP 的 R_sub 中位数判断质量区间，'
           '边界为 0.648243 和 0.803884。低、中、高三档的乘积分数下限分别为 0.250007、0.374369、0.537972。'
           '带最低门限的方案把第一档下限提高至 0.275263。','',
           '三种子验证在两个混合条件中统一选择参数。补充同档实验使用相同参数，再按五档验证的等权结果核验扩展条件，'
           '只在 S7-A 参考组读取真实档位。每个场景使用同类输入训练及测试，跨场景共用筛选规则。'
           '实测和四个标称加噪档的 U2 与 S7-A 参考组按原索引、完整筛选掩码和三元组顺序复用 S7-B1 的 100 份结果。'
           '其余 320 份正式结果来自本次训练，全部 420 份测试坐标均核对了索引、MDE 和 P95。'
           '十个种子反映同一场景和同一噪声日程下的训练波动。','',
           '[七场景汇总](all_scenarios.csv) · [全场景配对](all_paired_summary.csv) · [空间统计](spatial_summary.csv) · '
           '[低噪声与强噪声分层](noise_subgroups.csv) · [验证阶段全部种子](pilot_validation.csv)','',
           '![各场景配对误差](paired_effects.png)','',
           '图中虚线为 3 cm 的绝对收益参考。右列 0 dB 的差值超出横轴范围，图内单独标出均值。','',
           '## 同档训练及同档测试','',
           '| 条件 | 方法 | MDE ± SD (m) | P95 ± SD (m) | TW | CT | KS | RD | 镜像 | AP 覆盖 | ≥2 准确 AP 记录 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for state,title in zip(levels,names[2:]):
        for m in methods:
            a,c=summary[state,m],coverage[state,m]
            vals=[f"{float(a[k+'_mean']):.3f} ± {float(a[k+'_sd']):.3f}" for k in ['MDE','P95']]
            vals.extend(f"{float(a[k+'_mean']):.3f}" for k in ['TW','CT','KS','RD'])
            vals.extend([a['mirrors']+'/10',f"{float(c['ap_coverage']):.1%}",f"{float(c['accurate_ge2']):.1%}"])
            intro.append('| '+' | '.join([title,m,*vals])+' |')
    intro.extend(['','[同档验证](homogeneous/pilot_summary.csv) · [同档指标与标准差](homogeneous/summary.csv) · '
                  '[同档逐种子指标](homogeneous/per_seed_metrics.csv) · [同档配对差值](homogeneous/paired_summary.csv) · '
                  '[历史掩码核验](homogeneous/mask_equivalence.csv) · [同档空间覆盖](homogeneous/spatial_coverage.csv)','',
                  '## 两种混合条件的实验设置',''])
    path.write_text('\n'.join(intro)+body,encoding='utf-8')
    write_json(root/'final_audit.json',dict(paired_method_scores=len(keys),legacy_results=100,
               noise_schedules=2,formal_seeds=cfg['formal_seeds'],rechecked_all_errors=True))


if __name__=='__main__':
    main()
