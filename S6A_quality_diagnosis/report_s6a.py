"""Plot S6-A quality statistics and build the experiment report."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_s6a import PRIMARY, read_json, read_npz


COLORS = ('#263a52', '#2a83b7', '#198567', '#c47f29', '#a73e3d')
SHORT = {'measured':'Measured', 'snr30':'30 dB', 'snr20':'20 dB', 'snr10':'10 dB', 'snr0':'0 dB'}
DISPLAY = {PRIMARY:'Linear-fit residual', 'abs_fit_slope_rad_mhz':'Absolute phase slope',
           'mean_r_sub':'AP mean R_sub', 'r_sub':'Pair R_sub', 'r_pair':'AP R_pair',
           'ap_r_pair':'AP R_pair', 'ap_snr_db':'AP SNR', 'snr_db':'SNR',
           'disagreement_deg':'Pair disagreement', 'power_db':'Windowed power',
           'delay_spread_ns':'CIR delay spread'}


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def num(value):
    return float(value) if value else np.nan


def fmt(value, format_spec='.2f'):
    x = num(value)
    return format(x,format_spec) if np.isfinite(x) else '—'


def save(fig, path):
    fig.savefig(path, dpi=176, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def simple_axes(axes):
    for a in axes:
        a.grid(alpha=.22)
        a.set_axisbelow(True)
        for key in ('top','right'):
            a.spines[key].set_visible(False)


def plot_noise(root, states, data, coverage):
    by = {(r['condition'],r['scope']):r for r in coverage if r['level']=='ap' and r['split']=='test'}
    x = np.arange(len(states))
    labels = [SHORT[n] for n in states]
    fig, axes = plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    for scope, label, color, marker in [('all','All observations',COLORS[0],'o'),
                                         ('Q1','Q1 per condition',COLORS[2],'s'),
                                         ('Q1_measured','Frozen measured Q1',COLORS[1],'^'),
                                         ('Q1_original_snr','Q1 with original SNR',COLORS[3],'D')]:
        v = [by[s,scope] for s in states]
        axes[0].plot(x,[num(r['coverage']) for r in v],marker=marker,label=label,color=color)
        if scope!='Q1_original_snr':
            axes[1].plot(x,[num(r['mae_deg']) for r in v],marker=marker,label=label,color=color)
    ids = data['test']
    vals = [data['ap_fit_residual_deg'][i,ids].ravel() for i in x]
    box = axes[2].boxplot(vals,positions=x,showfliers=False,patch_artist=True,widths=.54)
    for patch,color in zip(box['boxes'],COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(.42)
    axes[0].set(title='AP observation coverage',ylabel='Fraction of test observations',ylim=(-.025,1.05))
    axes[1].set(title='M2 direction error',ylabel='Projection angle MAE (°)')
    axes[2].set(title='Phase fit residual',ylabel='AP median residual (°)')
    axes[0].legend(fontsize=7,loc='center left')
    for a in axes:
        a.set(xticks=x,xticklabels=labels,xlabel='Injected SNR')
    simple_axes(axes)
    save(fig,root/'noise_coverage.png')


def plot_correlations(root, states, rows):
    look = {(r['condition'],r['level'],r['scope'],r['metric']): num(r['spearman'])
            for r in rows if r['split']=='test' and r['group']=='all'}
    by_level = {'ap':(PRIMARY,'abs_fit_slope_rad_mhz','mean_r_sub','r_pair','snr_db','disagreement_deg',
                     'power_db','delay_spread_ns'),
                'pair':(PRIMARY,'abs_fit_slope_rad_mhz','r_sub','ap_r_pair','snr_db','disagreement_deg',
                        'power_db','delay_spread_ns')}
    fig,axes = plt.subplots(2,2,figsize=(11.5,8),layout='constrained')
    colors = plt.get_cmap('RdBu_r').copy()
    colors.set_bad('#eeeeee')
    for li,(level,metrics) in enumerate(by_level.items()):
        for si,scope in enumerate(('all','Q1')):
            ax = axes[li,si]
            matrix = np.array([[look[s,level,scope,k] for s in states] for k in metrics])
            im = ax.imshow(matrix,aspect='auto',cmap=colors,vmin=-1,vmax=1)
            ax.set(xticks=np.arange(len(states)),xticklabels=[SHORT[s] for s in states],
                   yticks=np.arange(len(metrics)),yticklabels=[DISPLAY[k] for k in metrics],
                   title=f'{level.upper()} · {"All observations" if scope=="all" else "Q1 selected"}')
            for i,j in np.ndindex(matrix.shape):
                v = matrix[i,j]
                ax.text(j,i,f'{v:+.2f}' if np.isfinite(v) else '—',fontsize=8,
                        color='white' if abs(v)>.62 else '#17283a',ha='center',va='center')
    fig.colorbar(im,ax=axes,label='Spearman ρ with absolute direction error',shrink=.88)
    save(fig,root/'quality_correlations.png')


def plot_bins(root, states, rows):
    fig,axes = plt.subplots(2,2,figsize=(10.4,7.1),layout='constrained')
    for yi,scope in enumerate(('all','Q1')):
        for xi,metric in enumerate((PRIMARY,'mean_r_sub')):
            a = axes[yi,xi]
            for st,color in zip(states,COLORS):
                values = [r for r in rows if r['condition']==st and r['level']=='ap' and r['scope']==scope
                          and r['metric']==metric and int(r['observations'])>0]
                if values:
                    x = [num(r['metric_median']) for r in values]
                    a.plot(x,[num(r['mae_deg']) for r in values],marker='o',color=color,label=SHORT[st])
            a.set(title=f'M2 · {"All observations" if scope=="all" else "Q1 selected"}',
                  xlabel='Median fit residual (°)' if metric==PRIMARY else 'Median AP mean R_sub',
                  ylabel='Projection angle MAE (°)')
    axes[0,0].legend(fontsize=8)
    simple_axes(axes.flat)
    save(fig,root/'residual_binned.png')


def plot_incremental(root, states, inc, risk):
    fig,axes = plt.subplots(2,2,figsize=(11.5,7.0),layout='constrained')
    for i,level in enumerate(('ap','pair')):
        for scope,color,offset in [('all',COLORS[0],-.08),('Q1',COLORS[2],.08)]:
            values = {(v['condition']):v for v in inc if v['level']==level and v['scope']==scope}
            pos = np.arange(len(states))+offset
            axes[i,0].plot(pos,[num(values[s]['residual_spearman']) for s in states],marker='o',
                           color=color,linestyle='--',label=f'{scope} · marginal')
            axes[i,0].plot(pos,[num(values[s]['residual_partial_q1_spearman']) for s in states],marker='s',
                           color=color,label=f'{scope} · controlling Q1')
            first = True
            for j,s in enumerate(states):
                vals = [v for v in risk if v['level']==level and v['scope']==scope
                        and v['condition']==s and float(v['fraction'])==.5]
                if not vals:
                    continue
                v = vals[0]
                y = num(v['delta_mae_deg'])
                lo, hi = (num(v[k]) for k in ('conditional_delta_mae_ci_low_deg','conditional_delta_mae_ci_high_deg'))
                axes[i,1].vlines(pos[j],lo,hi,color=color,lw=1.4)
                axes[i,1].scatter(pos[j],y,color=color,label=scope if first else None,zorder=3)
                first = False
        axes[i,0].set(title=f'{level.upper()} · residual vs direction error',ylabel='Spearman ρ')
        axes[i,1].set(title=f'{level.upper()} · adding fit residual at 50% retained',ylabel='Δ MAE (°), lower is better')
        for a in axes[i]:
            a.set(xticks=np.arange(len(states)),xticklabels=[SHORT[s] for s in states])
            a.axhline(0,color='#64748b',linestyle=':',lw=1)
    for a in axes[0]:
        a.legend(fontsize=8)
    simple_axes(axes.flat)
    save(fig,root/'residual_incremental.png')


def report(root, cfg, coverage, correlations, inc, risk):
    test_ap = {(r['condition'],r['scope']):r for r in coverage if r['level']=='ap' and r['split']=='test'}
    test_corr = {(r['condition'],r['scope'],r['level'],r['metric']):r for r in correlations
                 if r['split']=='test' and r['group']=='all'}
    idx = {(r['condition'],r['level'],r['scope']):r for r in inc}
    selected = {(r['condition'],r['level'],r['scope']):r for r in risk if float(r['fraction'])==.5}
    text = [
        '# S6-A · CSI 质量与方向误差诊断', '',
        '**拟合残差能标记实测全量中的高误差观测，但在本次固定划分和加噪协议下，证据不足以支持把它加入 Q1 作为独立不确定性权重。**', '',
        '沿用 S5-E 验证的 Local 流程。四个 AP 分别做阵内相对 CPO/STO 校准，并独立估计、补偿公共 STO。'
        '无额外加噪组的 13 抽头、M2、相位和 Q1 掩码逐记录复现 S5-D Local。'
        '沿用 cf02–cf04 的 16,681 条 stride5 记录以及原 10,676/2,669/3,336 的训练、验证、测试划分。'
        'UE 真值只用于计算离线方向误差，未训练神经网络。', '',
        '## 条件与观测定义', '',
        '- Measured 为实测 CSI 经过 Local 校准。四个加噪组在校准前施加独立圆对称复高斯噪声，'
        '注入 SNR 取 30、20、10、0 dB，以每条记录每个 AP 的八通道与 128 个有效子载波的实测平均功率为标尺。'
        '同一记录在各噪声强度下复用同一标准噪声实现，AP、阵元及频点各自独立。每档重做 Local 公共 STO。'
        '这些值标记额外噪声强度，实测噪声仍在数据中。',
        '- 保留 DC 两侧的 128 个相同频点。每对相邻阵元的共轭相位沿频率解缠后，以实际频率做等权线性最小二乘。'
        '主残差为拟合残差绕回 ±π 后的 RMSE，另存解缠残差 RMSE、斜率（rad/MHz）和去趋势圆周一致性。'
        'AP 层面的拟合指标取六对中位数。低信噪比下解缠斜率可能包含跳变，统计中同时保留符号和绝对值。',
        '- 单对方向和 AP 的 M2 均沿用 S4 的实际频率估计器。方向差异用单对与其余五对等权融合的水平投影角之差，'
        'AP 级取六个差异的中位数。参考方向由 AP 中心指向真实 UE，并投影到阵列水平轴。'
        '功率和 RMS 时延扩展分别从对应两通道或八通道的固定 13 个 CIR 抽头计算。',
        '- Q1 阈值保持为平均 R_sub ≥ 0.90、R_pair ≥ 0.80、八通道中位 SNR ≥ 10 dB。'
        '加噪后按实测带内功率和原记录 SNR 估计原噪声功率，再把已知的注入噪声方差计入 Q1 的 SNR。'
        '这是本次仿真的功率记账方式。另报告沿用原 SNR 值的门限敏感性，以及固定实测 Q1 子集的配对误差。'
        '单对分析继承所在 AP 的 Q1 掩码。', '',
        '## 噪声、误差与覆盖率', '',
        '下表为原测试集 AP 级 M2 的水平投影角统计。', '',
        '| 条件 | 全量 MAE | 全量 P95 | 当前 Q1 覆盖 | 当前 Q1 MAE | 固定实测 Q1 子集 MAE |',
        '| --- | ---: | ---: | ---: | ---: | ---: |'
    ]
    for state in cfg['noise_conditions']:
        a,q,frozen = (test_ap[state,s] for s in ('all','Q1','Q1_measured'))
        text.append(f"| {SHORT[state]} | {fmt(a['mae_deg'])} | {fmt(a['p95_deg'])} | "
                    f"{fmt(q['coverage'],'.2%')} | {fmt(q['mae_deg'])} | {fmt(frozen['mae_deg'])} |")
    text.extend(['', '角度单位为度。覆盖为零时，用破折号表示缺少可评价观测。', '',
                 f"注入 10 dB 时，使用仿真合成 SNR 的 Q1 覆盖为 {fmt(test_ap['snr10','Q1']['coverage'],'.2%')}，"
                 f"保留原 SNR 的敏感性对照为 {fmt(test_ap['snr10','Q1_original_snr']['coverage'],'.2%')}。"
                 f"固定实测 Q1 子集上的 M2 MAE 为 {fmt(test_ap['snr10','Q1_measured']['mae_deg'])}°。"
                 '加噪条件之间的动态 Q1 误差同时受到入选观测变化的影响。', '',
                 '## 拟合残差的增量信息', '',
                 '相关性按条件、训练／验证／测试划分、AP 和固定阵元对统计。分箱边界由验证集五分位确定。'
                 '基准风险分数等权合并 Q1 三个指标的验证集逆向百分位，增量分数为 75% 基准加 25% 拟合残差百分位。'
                 '比较以相同测试观测和相同保留比例进行，分数计算和分箱边界均不使用 UE 真值。'
                 '表中的 ΔMAE 为增量分数减基准，负值表示改善。区间为固定筛选结果下、按文件分层重采样 20 秒块获得的 95% 区间。'
                 '样本过少时跳过风险比较。', '',
                 '| 条件 | 级别 | 观测 | 残差 ρ | 控制 Q1 的偏 ρ | 基准 → 加残差 ρ | 保留 50% 的 ΔMAE 和区间 (°) |',
                 '| --- | --- | --- | ---: | ---: | ---: | ---: |'])
    for state in cfg['noise_conditions']:
        for level in ('ap','pair'):
            for scope in ('all','Q1'):
                r = idx[state,level,scope]
                ret = selected.get((state,level,scope))
                interval = (f"{fmt(ret['delta_mae_deg'],'+.3f')} [{fmt(ret['conditional_delta_mae_ci_low_deg'],'+.3f')}, "
                            f"{fmt(ret['conditional_delta_mae_ci_high_deg'],'+.3f')}]" if ret else '—')
                text.append(f"| {SHORT[state]} | {level.upper()} | {scope} · {int(r['test']):,} | "
                            f"{fmt(r['residual_spearman'],'+.3f')} | {fmt(r['residual_partial_q1_spearman'],'+.3f')} | "
                            f"{fmt(r['q1_spearman'],'+.3f')} → {fmt(r['augmented_spearman'],'+.3f')} | {interval} |")
    clean = test_corr['measured','all','ap',PRIMARY]
    clean_q1 = test_corr['measured','Q1','ap',PRIMARY]
    pair = idx['measured','pair','all']
    matched_all = selected['measured','ap','all']
    matched_q1 = selected['measured','ap','Q1']
    clean_best = sorted([r for r in correlations if r['condition']=='measured' and r['scope']=='all' and r['level']=='ap'
                         and r['group']=='all' and r['split']=='test' and r['metric'] in DISPLAY and r['spearman']],
                        key=lambda r:abs(num(r['spearman'])),reverse=True)[:3]
    text.extend(['', '## 实验观察', '',
                 f"- 实测 AP 残差与方向误差的 Spearman ρ 为 {fmt(clean['spearman'],'+.3f')}（全量）"
                 f"和 {fmt(clean_q1['spearman'],'+.3f')}（Q1）。控制三项现有质量指标后，"
                 f"全量 AP 偏 ρ 为 {fmt(idx['measured','ap','all']['residual_partial_q1_spearman'],'+.3f')}。",
                 '- 实测全量 AP 上绝对相关性较高的指标包括 '+
                 '、'.join(f"{DISPLAY[r['metric']]}（{fmt(r['spearman'],'+.3f')}）" for r in clean_best)+'。',
                 f"- 实测单对残差控制 Q1 后的偏 ρ 为 {fmt(pair['residual_partial_q1_spearman'],'+.3f')}，"
                 f"进一步控制该阵元对自身的 R_sub 后为 {fmt(pair['residual_partial_q1_and_pair_r_sub_spearman'],'+.3f')}。"
                 '同一 AP 的六对和相邻时刻观测共享信道，相关系数按描述性统计解释。',
                 f"- 实测 AP 全量和 Q1 观测都保留 50% 时，加入残差使 MAE 分别增加 "
                 f"{fmt(matched_all['delta_mae_deg'],'.3f')}° 和 {fmt(matched_q1['delta_mae_deg'],'.3f')}°。"
                 f"实测 Q1 的配对区间为 [{fmt(matched_q1['conditional_delta_mae_ci_low_deg'],'+.3f')}, "
                 f"{fmt(matched_q1['conditional_delta_mae_ci_high_deg'],'+.3f')}]°。"
                 '这项比较衡量预定的百分位权重组合在同场景上的表现。'
                 '本实验使用一组配对的合成噪声实现，也保留了实测环境的传播偏差。', '',
                 '[方向误差和覆盖](error_and_coverage.csv) · [相关性](correlations.csv) · [验证分箱](validation_binned_test.csv) · '
                 '[增量相关性](residual_incremental.csv) · [同覆盖率比较](matched_coverage.csv)', '',
                 '[噪声和覆盖率图](noise_coverage.png) · [相关性热力图](quality_correlations.png) · '
                 '[残差分箱图](residual_binned.png) · [增量信息图](residual_incremental.png)', ''])
    (root/'S6A_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    verification = read_json(root/'analysis_verification.json')
    assert verification['test_records']==3336 and verification['training_runs']==0
    data = read_npz(root/'quality_observations.npz')
    coverage = read_rows(root/'error_and_coverage.csv')
    corr = read_rows(root/'correlations.csv')
    bins = read_rows(root/'validation_binned_test.csv')
    inc = read_rows(root/'residual_incremental.csv')
    risk = read_rows(root/'matched_coverage.csv')
    states = list(cfg['noise_conditions'])
    plot_noise(root, states, data, coverage)
    plot_correlations(root, states, corr)
    plot_bins(root, states, bins)
    plot_incremental(root, states, inc, risk)
    report(root, cfg, coverage, corr, inc, risk)
    print('Saved four plots and S6A_REPORT.md',flush=True)


if __name__=='__main__':
    main()
