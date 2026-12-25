"""Visualize paired test results and summarize the selected pair-weighting methods."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METHODS = {'equal': 'M2 equal', 'inverse_residual': 'Inverse residual variance', 'r_sub': 'R_sub weighted'}
NAMES = {'measured':'Measured', 'snr30':'30 dB', 'snr20':'20 dB', 'snr10':'10 dB', 'snr0':'0 dB'}
COLORS = ('#26394b', '#ba642d', '#187e72')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def number(x):
    return float(x) if x else np.nan


def fmt(x, spec='.3f'):
    n = number(x)
    return format(n,spec) if np.isfinite(n) else '—'


def save(fig,path):
    for ax in fig.axes:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        for key in ('top','right'):
            ax.spines[key].set_visible(False)
    fig.savefig(path,dpi=174,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_cdf(path,data):
    states,methods = data['conditions'],data['methods']
    ids = data['test']
    q1_upper = 10*np.ceil(data['ap_error_deg'][:,ids][data['q1'][:,ids]].max()/10)
    fig,axes = plt.subplots(2,len(states),figsize=(15.2,6.3),sharey=True,layout='constrained')
    for ci,c in enumerate(states):
        q1 = data['q1'][ci,ids]
        tests = data['ap_error_deg'][ci,ids]
        for row,mask in enumerate((np.ones_like(q1),q1)):
            ax = axes[row,ci]
            ax.set(title=f'{NAMES[c]} · {"All" if row==0 else "Q1"}',
                   xlabel='Projection error (°)', xlim=(0,180 if row==0 else q1_upper),ylim=(0,1.025))
            if ci==0:
                ax.set_ylabel('CDF')
            if not mask.any():
                ax.text(.5,.52,'No Q1 observations',transform=ax.transAxes,ha='center',color='#475569')
                continue
            for mi,method in enumerate(methods):
                v = np.sort(tests[...,mi][mask])
                ax.plot(v,np.arange(1,len(v)+1)/len(v),color=COLORS[mi],
                        ls=('-','--','-.')[mi],lw=1.55,label=METHODS[method])
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Held-out evaluation · same records and fixed Q1 masks',fontsize=13)
    save(fig,path/'direction_error_cdf.png')


def plot_paired(root,data,pairs):
    states,methods = data['conditions'],data['methods']
    lookup = {(q['condition'],q['scope'],q['method']):q for q in pairs if q['group']=='all'}
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,scope in enumerate(('all','Q1')):
        ax = axes[i]
        ticks = np.arange(len(states))
        for m,method in enumerate(methods[1:]):
            x = ticks + (-.12 if m==0 else .12)
            items = [lookup[s,scope,method] for s in states]
            ax.vlines(x,[number(v['mae_ci_low_deg']) for v in items],
                      [number(v['mae_ci_high_deg']) for v in items],color=COLORS[m+1],lw=1.6)
            ax.scatter(x,[number(v['delta_mae_deg']) for v in items],color=COLORS[m+1],label=METHODS[method],zorder=3)
        ax.axhline(0,linestyle=':',lw=1,color='#475569')
        ax.set(title='All test observations' if i==0 else 'Q1 observations',xticks=ticks,
               xticklabels=[NAMES[s] for s in states],ylabel='Paired MAE change (°)')
    axes[0].legend(fontsize=8)
    save(fig,root/'paired_mae_effect.png')

    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,scope in enumerate(('all','Q1')):
        ax = axes[i]
        for m,method in enumerate(methods[1:]):
            for ci,state in enumerate(states):
                row = lookup[state,scope,method]
                if not int(row['observations']):
                    continue
                x = ci+(-.16 if m==0 else .16)
                lo,med,hi = (number(row[key]) for key in
                             ('paired_delta_p05_deg','paired_delta_median_deg','paired_delta_p95_deg'))
                ax.vlines(x,lo,hi,color=COLORS[m+1],lw=3,alpha=.65)
                ax.scatter(x,med,color=COLORS[m+1],zorder=3,label=METHODS[method] if ci==0 else None)
        ax.axhline(0,linestyle=':',lw=1,color='#475569')
        ax.set(title='All test observations' if i==0 else 'Q1 observations',
               xticks=np.arange(len(states)),xticklabels=[NAMES[s] for s in states],
               ylabel='Change in absolute error (°) · median, 5–95%')
    axes[0].legend(fontsize=8)
    save(fig,root/'paired_error_distribution.png')


def describe(data,plan,metrics,pairs,root):
    schemes = data['methods']
    states = data['conditions']
    table = {(r['condition'],r['scope'],r['method']):r for r in metrics if r['split']=='test' and r['group']=='all'}
    delta = {(r['condition'],r['scope'],r['method']):r for r in pairs if r['group']=='all'}
    text = [
        '# S6B1 · 水平阵元对加权融合', '',
        '**原 M2 等权在本次数据和噪声设置下表现更稳定。** 残差逆方差在各有观测的测试条件下均提高 MAE。'
        'R_sub 加权在轻噪声下接近等权，在较强噪声的全量观测上误差增加。'
        '固定 Q1 后，两种方法均未降低任何一档的测试 MAE。', '',
        '实验复用 S6-A 的 16,681 条 stride5 记录、四个 AP、128 个子载波和同一组复高斯噪声实现。'
        '每档噪声沿用该档 S6-A 已保存的 Q1 掩码。重放的逐对相位、拟合残差、R_sub 和 M2 等权估计与归档逐值一致。'
        '参数选择只读取原验证集的参考方向，测试使用原 3,336 条记录。全程离线计算。', '',
        '## 逐阵元对融合', '',
        '三组均从六个水平相邻阵元对的同频共轭乘积取得单位相量，再在每个子载波上做复数融合。'
        '权重在一个记录及 AP 内跨频点共用，并归一到和为 1。融合后使用同一个实际频率方向余弦估计器和相同的端射分支处理。'
        '误差为相对于 AP 中心几何方向的水平投影角绝对误差。方向真值只用于离线选参和评价。', '',
        '| 方法 | 六个阵元对的权重 | 验证选定参数 |',
        '| --- | --- | --- |',
        '| 原 M2 | 等权 | — |',
        f"| 残差逆方差 | 1/(σ²+τ²)，σ 为 S6-A 圆周拟合残差 RMSE | τ = {plan['methods']['inverse_residual']['parameter']:g}° |",
        f"| R_sub 加权 | R_sub 的 γ 次幂 | γ = {plan['methods']['r_sub']['parameter']:g} |", '',
        '在验证集上按各条件合并后的 Q1 观测 MAE 选参，P95 用于次级排序。每个加权方法对全部噪声条件共用一组参数。'
        '合并观测按观测数计权，0 dB 无合格样本。两种方法都选中了各自候选网格中最接近等权的设置。', '',
        '## 测试集误差', '',
        '以下误差单位为度。每行三种方法使用同一批 AP 观测。', '',
        '| 条件 | 观测 | 数量 | 原 M2 MAE / P95 | 残差逆方差 MAE / P95 | R_sub MAE / P95 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for state in states:
        for scope in ('all','Q1'):
            scores = [table[state,scope,s] for s in schemes]
            values = [' / '.join(fmt(r[k]) for k in ('mae_deg','p95_deg')) if int(r['observations']) else '—'
                      for r in scores]
            text.append(f"| {NAMES[state]} | {scope} | {int(scores[0]['observations']):,} | {' | '.join(values)} |")
    text.extend(['','## 配对变化与稳定性','',
                 '对每条记录、每个 AP 计算加权组绝对误差减等权组绝对误差。'
                 '表中为 ΔMAE 和按采集文件分层重采样 20 秒时间块得到的 95% 区间，负值表示改善。'
                 '误差 P95 的变化与逐观测差值的 P95 分开保存。', '',
                 '| 条件 | 观测 | 残差逆方差 ΔMAE [区间] | R_sub ΔMAE [区间] |',
                 '| --- | --- | ---: | ---: |'])
    for state in states:
        for scope in ('all','Q1'):
            cells = []
            for m in schemes[1:]:
                row = delta[state,scope,m]
                cells.append(f"{fmt(row['delta_mae_deg'],'+.3f')} [{fmt(row['mae_ci_low_deg'],'+.3f')}, "
                             f"{fmt(row['mae_ci_high_deg'],'+.3f')}]" if int(row['observations']) else '—')
            text.append(f"| {NAMES[state]} | {scope} | {' | '.join(cells)} |")
    text.append('')
    for m in schemes[1:]:
        r = delta['measured','Q1',m]
        q = table['measured','Q1',m]
        impacts = [delta[c,scope,m] for c in states for scope in ('all','Q1')]
        patterns = []
        for scope in ('all','Q1'):
            tested = [v for v in impacts if int(v['observations']) and v['scope']==scope]
            better = sum(number(v['delta_mae_deg'])<0 for v in tested)
            supported = sum(number(v['mae_ci_high_deg'])<0 for v in tested)
            patterns.append(f"{scope} 的 {better}/{len(tested)} 档 MAE 下降，{supported}/{len(tested)} 档配对区间全低于零")
        text.append(f"- **{METHODS[m]}** 在实测 Q1 的 ΔMAE 为 {fmt(r['delta_mae_deg'],'+.3f')}°，"
                    f"ΔP95 为 {fmt(r['delta_p95_deg'],'+.3f')}°，平均有效阵元对数为 {fmt(q['effective_pairs_mean'],'.2f')}。"
                    f"{'。'.join(patterns)}。")
    text.extend(['','所有加噪档共用同一组随机实现，档位间的变化是配对观察。'
                 '10 dB 的 Q1 覆盖较小，0 dB 的 Q1 缺少可评价观测。', '',
                 '[验证选参](validation_scan.csv) · [锁定参数](locked_plan.json) · [分组测试指标](summary.csv) · '
                 '[配对差值统计](paired_test_summary.csv)', '',
                 '[误差 CDF](direction_error_cdf.png) · [逐观测差值分布](paired_error_distribution.png) · '
                 '[配对 MAE](paired_mae_effect.png)', ''])
    (root/'S6B1_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    cfg = load_json(Path('config.json'))
    root = Path(cfg['output'])
    verify = load_json(root/'verification.json')
    assert verify['models_trained']==0 and verify['selected_on_validation_only']
    with np.load(root/'paired_observations.npz',allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    metrics,pairs = (rows(root/name) for name in ('summary.csv','paired_test_summary.csv'))
    plan = load_json(root/'locked_plan.json')
    plot_cdf(root,data)
    plot_paired(root,data,pairs)
    describe(data,plan,metrics,pairs,root)
    print('Saved S6B1_REPORT.md and three paired test figures',flush=True)


if __name__=='__main__':
    main()
