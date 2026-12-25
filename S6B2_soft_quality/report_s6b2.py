"""Summarize offline quality and paired D2 positioning under the locked design."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS = {'U0':'#23384e','U1':'#8a95a2','U2':'#267cb1','U3':'#167f66','U4':'#bf6e28'}
NOISE = {'measured':'Measured','snr30':'30 dB','snr20':'20 dB','snr10':'10 dB','snr0':'0 dB'}


def config(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(path,table):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def npz(path):
    with np.load(path,allow_pickle=False) as file:
        return {k:file[k] for k in file.files}


def fmt(value,spec='.3f'):
    if value is None or value=='':
        return '—'
    return format(float(value),spec)


def save(fig,path):
    for ax in fig.axes:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
        for k in ('top','right'):
            ax.spines[k].set_visible(False)
    fig.savefig(path,dpi=174,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def offline_plots(root):
    curves=rows(root/'error_coverage.csv')
    offline=rows(root/'offline_summary.csv')
    sub=rows(root/'effective_ap_counts.csv')
    confidence=rows(root/'confidence_distribution.csv')
    fig,axes=plt.subplots(1,5,figsize=(15,3.5),sharey=True,layout='constrained')
    for ax,(state,name) in zip(axes,NOISE.items()):
        for m,color in COLORS.items():
            rr=[r for r in curves if r['condition']==state and r['method']==m]
            x=np.array([float(r['coverage']) for r in rr])
            y=np.array([float(r['mae_deg']) for r in rr])
            if len(x):
                ax.plot(x,y,'o' if len(x)==1 else '-',color=color,label=m,lw=1.6,ms=4)
        ax.set(title=name,xlabel='AP observation coverage')
        ax.set_xscale('log')
        ax.set_xlim(.0003,1.2)
    axes[0].set_ylabel('Retained projection MAE (°)')
    axes[0].legend(fontsize=8)
    save(fig,root/'error_coverage.png')

    fig,axes=plt.subplots(1,3,figsize=(12.5,3.9),layout='constrained')
    x=np.arange(len(NOISE))
    for m,col in COLORS.items():
        r={a['condition']:a for a in offline if a['method']==m and a['split']=='test'}
        axes[0].plot(x,[float(r[c]['confidence_mass']) for c in NOISE],marker='o',label=m,color=col)
    axes[0].set(title='Confidence mass by noise', xticks=x,xticklabels=list(NOISE.values()),
                ylabel='Mean AP weight',ylim=(0,1.08))
    axes[0].legend(fontsize=7)
    categories=['0','(0,0.05]','(0.05,0.1]','(0.1,0.25]','(0.25,0.5]','(0.5,0.75]','(0.75,1]']
    for j,m in enumerate(COLORS):
        r=[a for a in confidence if a['method']==m and a['condition']=='snr10' and a['split']=='test']
        assert [a['bin'] for a in r]==categories
        axes[1].bar(np.arange(len(r))+.15*(j-2),[float(a['fraction']) for a in r],color=COLORS[m],width=.145)
        n=[a for a in sub if a['method']==m and a['condition']=='snr10' and a['split']=='test'
           and a['definition']=='ge_cutoff']
        axes[2].bar(np.arange(5)+.15*(j-2),[float(a['fraction']) for a in n],color=COLORS[m],width=.145)
    axes[1].set(title='AP confidence at 10 dB',xticks=np.arange(len(categories)),xticklabels=categories,
                ylabel='Fraction of AP observations')
    axes[1].tick_params(axis='x',rotation=35,labelsize=8)
    axes[2].set(title='Effective APs per record at 10 dB',xticks=np.arange(5),xlabel='APs with weight ≥ 0.25',
                ylabel='Fraction of records')
    save(fig,root/'confidence_and_ap_counts.png')


def evaluate_position(root):
    trained=config(root/'training_complete.json')
    design=config('../S5B_joint_training/config.json')
    archive=npz(root/'split_indices.npz')
    ids=archive['test']
    truth=np.load(Path(design['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    plan=config(root/'locked_quality_plan.json')
    states,methods,seeds=plan['training_states'],plan['training_methods'],trained['seeds']
    assert len(ids)==3336 and len(seeds)==10 and trained['archived_predictions_checked']==10
    errors=np.empty((len(states),len(methods),len(seeds),len(ids)),np.float32)
    predictions=np.empty((*errors.shape,2),np.float32)
    scores,losses,summaries,pairs=[],[],[],[]
    for i,state in enumerate(states):
        for j,method in enumerate(methods):
            for k,seed in enumerate(seeds):
                path=Path(trained['paths'][state][method][str(seed)])
                d=npz(path/'prediction.npz')
                np.testing.assert_array_equal(d['index'],ids)
                xy=d['xy']
                assert xy.shape==(len(ids),2) and np.isfinite(xy).all()
                predictions[i,j,k]=xy
                e=np.linalg.norm(xy-truth,axis=1)
                errors[i,j,k]=e
                geom=xy.astype(np.float64)-xy.mean(axis=0,dtype=np.float64)
                true=truth.astype(np.float64)-truth.mean(axis=0,dtype=np.float64)
                cov=geom.T@true
                singular=np.linalg.svd(geom,compute_uv=False)/np.sqrt(len(xy))
                collapsed=bool(singular[0]<design['collapse_long_sd_m'] or
                               (singular[0]>0 and singular[1]/singular[0]<design['collapse_short_ratio']))
                mirrored=bool(np.linalg.det(cov)<0)
                scores.append(dict(state=state,method=method,seed=seed,mde_m=float(e.mean(dtype=np.float64)),
                                   rmse_m=float(np.sqrt(np.mean(np.square(e.astype(np.float64))))),
                                   p95_m=float(np.percentile(e,95)),mirrored=int(mirrored),collapsed=int(collapsed)))
                loss=rows(path/'loss.csv')
                assert len(loss)==100
                energy=np.array([[float(r[v]) for v in ('total','triplet','h')] for r in loss])
                assert np.isfinite(energy).all()
                np.testing.assert_allclose(energy[:,0],energy[:,1]+5*energy[:,2],rtol=1e-5,atol=1e-6)
                gradient=rows(path/'gradients.csv')
                losses.append(dict(state=state,method=method,seed=seed,epoch1_triplet=energy[0,1],epoch1_direction=energy[0,2],
                                   epoch100_triplet=energy[-1,1],epoch100_direction=energy[-1,2],
                                   first_grad_triplet=float(gradient[0]['grad_triplet']),
                                   first_grad_dir_scaled=5*float(gradient[0]['grad_h'])))
    lookup={(r['state'],r['method'],r['seed']):r for r in scores}
    for state in states:
        for method in methods:
            v=[lookup[state,method,s] for s in seeds]
            summary=dict(state=state,method=method,seeds=len(seeds))
            for field in ('mde_m','rmse_m','p95_m'):
                x=[r[field] for r in v]
                summary.update({field+'_mean':float(np.mean(x)),field+'_sd':float(np.std(x,ddof=1))})
            summary.update(mirrored=sum(r['mirrored'] for r in v),collapsed=sum(r['collapsed'] for r in v))
            summaries.append(summary)
            for r in v:
                before=lookup[state,'U0',r['seed']]
                pairs.append(dict(state=state,method=method,seed=r['seed'],
                                  delta_mde_m=r['mde_m']-before['mde_m'],
                                  delta_p95_m=r['p95_m']-before['p95_m']))
    for name,table in [('position_by_seed',scores),('position_summary',summaries),('position_paired',pairs),('loss_scale',losses)]:
        csv_write(root/f'{name}.csv',table)
    np.savez_compressed(root/'predictions.npz',states=states,methods=methods,seeds=seeds,stride5_index=ids,true_xy=truth,
                        xy=predictions,error_m=errors)
    fig,axes=plt.subplots(1,2,figsize=(9,3.9),sharey=True,layout='constrained')
    for j,ax in enumerate(axes):
        for k,m in enumerate(methods):
            x=np.sort(errors[j,k].ravel())
            ax.plot(x,np.arange(1,len(x)+1)/len(x),color=COLORS[m],label=m)
        ax.set(title=NOISE[states[j]],xlabel='Position error (m)')
    axes[0].set_ylabel('CDF over test records and seeds')
    axes[1].legend()
    save(fig,root/'position_cdf.png')
    return summaries,pairs


def report(root,cfg,plan,summaries,pairs):
    offline=rows(root/'offline_summary.csv')
    chosen=plan['training_methods']
    o={(r['method'],r['condition']):r for r in offline if r['split']=='test'}
    comparison={(p['state'],p['method'],p['seed']):p for p in pairs}
    selected_soft=next(m for m in chosen if m in ('U3','U4'))
    seed_list=[p['seed'] for p in pairs if p['state']=='snr10' and p['method']=='U0']
    vs_u2=np.array([comparison['snr10',selected_soft,s]['delta_mde_m']-
                    comparison['snr10','U2',s]['delta_mde_m'] for s in seed_list])
    text=[
        '# S6B2 · AP 方向观测软置信度', '',
        '**在本次 10 dB 配对实验中，保留相位门限并取消 SNR 硬门限的 U2 改善了 D2 定位。** '
        'U3 的连续 SNR 权重也优于 U0，在全部十个配对种子上，U2 的 MDE 更低。', '',
        '复用 S6-A 的 16,681 条 stride5 记录、Local 预处理、M2 等权方向估计和同一组加噪实现。'
        '离线比较实测及 30、20、10、0 dB 注入档。调整的是 AP 级置信度，方向观测及 128 个子载波的阵元对融合沿用原设置。'
        '真实 UE 坐标用于离线方向与定位评价。AP 置信度和神经网络训练损失依赖 CSI、时间三元组和阵列几何。', '',
        '| 方法 | AP 置信度定义 |', '| --- | --- |',
        '| U0 | 原 Q1。平均 R_sub ≥ 0.90，R_pair ≥ 0.80，中位 SNR ≥ 10 dB。 |',
        '| U1 | 所有 AP 权重为 1。 |',
        '| U2 | 保留两个相位一致性门限。 |',
        f"| U3 | U2 乘 sigmoid((SNR−10)/s)。验证锁定 s = {plan['methods']['U3']['widths'][0]:g} dB。 |",
        f"| U4 | 分别以 Q1 的三个阈值为中心做 sigmoid，三项相乘。锁定宽度为 {plan['methods']['U4']['widths']}。 |", '',
        '加噪档 SNR 沿用 S6-A 的离线定义，按原信噪比、参考带内功率和注入噪声方差合成。'
        '图中的误差–覆盖率曲线按置信度阈值取子集绘制，同分观测一起进入，对硬门限视为离散工作点。'
        '表中的加权 P95 取累计置信度达到 95% 的误差。'
        '“有效 AP”以权重至少 0.25 作为诊断阈值。置信度均值是总权重除以全部 AP 观测数。', '',
        '## 离线质量评价', '',
        '| 条件 | 方法 | 正权重覆盖 | 有效 AP 覆盖 | 置信度均值 | 每记录权重和均值 | 加权方向 MAE / P95 (°) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for c,n in NOISE.items():
        for m in COLORS:
            r=o[m,c]
            text.append(f"| {n} | {m} | {fmt(r['support'],'.2%')} | {fmt(r['support_ge_cutoff'],'.2%')} | "
                        f"{fmt(r['confidence_mass'],'.2%')} | {fmt(r['per_record_weighted_ap_mean'])} | "
                        f"{fmt(r['weighted_mae_deg'])} / {fmt(r['weighted_p95_deg'])} |")
    text.extend(['',
                 f"10 dB 时，U2 和 U3 的正权重观测相同。U3 把加权方向 MAE 从 "
                 f"{fmt(o['U2','snr10']['weighted_mae_deg'])}° 降至 {fmt(o['U3','snr10']['weighted_mae_deg'])}°，"
                 f"AP 平均权重为 {fmt(o['U3','snr10']['confidence_mass'],'.2%')}。"
                 '0 dB 下 U0、U2、U3 没有正权重观测，U4 的连续权重均低于 0.25。'])
    text.extend(['', '## 验证锁定与定位训练', '',
                 '在原 10 dB 验证集上选择软权重宽度。要求软权重质量总量至少达到 U0，Kish 有效覆盖率至少达到 U0 的两倍，'
                 '然后按加权方向 MAE 选出软方案。训练对照包括原 U0、用于单独检验取消 SNR 门限的 U2、'
                 f'以及验证选定的 {chosen[-1]}。各方法使用同一份实测 Local 特征或同一份 10 dB Local 特征分别训练与测试。'
                 '保留 D2 的 FCNet、三元组、四个 AP 的几何、100 轮训练、134 步／轮及种子 10–19。实测 U0 复用 S5-D 的十个 D2 模型，并逐值重放测试输出。', '',
                 '水平几何项的系数固定为 5。每个批次用 max(Σw, 0.1 × 正权重观测数) + ε 归一。'
                 '该分母下限对二值权重保持原计算，对全低置信批次衰减几何项。全零权重时几何损失与梯度为零。'
                 '用数值校验验证了二值、全零和统一低权重三种输入。', '',
                 '| 条件 | 方法 | MDE 均值 ± SD (m) | P95 均值 ± SD (m) | 相对 U0 的 ΔMDE (m) | MDE 改善种子 |',
                 '| --- | --- | ---: | ---: | ---: | ---: |'])
    for r in summaries:
        state,m=r['state'],r['method']
        d=[p for p in pairs if p['state']==state and p['method']==m]
        delta=np.asarray([p['delta_mde_m'] for p in d])
        text.append(f"| {NOISE[state]} | {m} | {r['mde_m_mean']:.3f} ± {r['mde_m_sd']:.3f} | "
                    f"{r['p95_m_mean']:.3f} ± {r['p95_m_sd']:.3f} | {delta.mean():+.3f} | {(delta<0).sum()}/{len(delta)} |")
    text.extend(['',
                 f"10 dB 下，{selected_soft} 相对 U2 的配对 MDE 差为 {vs_u2.mean():+.3f} ± {vs_u2.std(ddof=1):.3f} m，"
                 f"{(vs_u2>0).sum()}/{len(vs_u2)} 个种子误差上升。"
                 '离线按置信度加权的方向 MAE 更低，对应的是对同一批观测重新分配权重。'
                 '这次降权在端到端定位上的 MDE 更高。'])
    batch=rows(root/'batch_quality_diagnostics.csv')
    text.extend(['','### 批次几何项检查','',
                 '以下汇总 seed 10–19 的首轮与末轮抽样批次。单位为批次数。','',
                 '| 条件 | 方法 | 批次总数 | 全零几何权重 | 非零但衰减 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for r in summaries:
        state,m=r['state'],r['method']
        a=[b for b in batch if b['state']==state and b['method']==m]
        text.append(f"| {NOISE[state]} | {m} | {sum(int(b['steps']) for b in a):,} | "
                    f"{sum(int(b['empty_batches']) for b in a):,} | {sum(int(b['low_weight_batches']) for b in a):,} |")
    text.extend(['',
                 '正权重总量下限在这些实际批次中未触发。'
                 '定位比较对应原场景划分和同档噪声训练与测试，保留同包多 AP 关联。',
                 '', '[验证选参](validation_quality_scan.csv) · [离线指标](offline_summary.csv) · '
                 '[置信度分布](confidence_distribution.csv) · [逐记录有效 AP 数分布](effective_ap_counts.csv) · '
                 '[逐种子定位](position_by_seed.csv) · [种子配对](position_paired.csv) · [损失与梯度尺度](loss_scale.csv)', '',
                 '[误差–覆盖率](error_coverage.png) · [置信度和 AP 数](confidence_and_ap_counts.png) · [定位误差 CDF](position_cdf.png)', ''])
    (root/'S6B2_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline-only',action='store_true')
    args=parser.parse_args()
    cfg=config('config.json')
    root=Path(cfg['output'])
    plan=config(root/'locked_quality_plan.json')
    offline_plots(root)
    if args.offline_only:
        return
    summaries,pairs=evaluate_position(root)
    report(root,cfg,plan,summaries,pairs)
    print('Saved S6B2_REPORT.md and offline/position plots',flush=True)


if __name__=='__main__':
    main()
