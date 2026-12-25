"""Plot and report the two-stage S7-B1 comparison."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from evaluate_s7b1 import csv_rows, key, read_json


HERE = Path(__file__).resolve().parent
COLORS = ('#626973', '#086854', '#7660a1', '#216eab', '#aa5a24', '#b63d5c')
LABELS = {'measured': 'Measured', 'snr15': '15 dB', 'snr10': '10 dB', 'snr5': '5 dB', 'snr0': '0 dB'}
BASELINE = 'D2-U2'
FIXED = 'D2-S7A-Fixed'


def finish(fig, path):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def comparison(root, states, methods, by, cov):
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.25), layout='constrained')
    for method, color in zip(methods, COLORS):
        for ax, metric in zip(axs[:2], ('MDE', 'P95')):
            y = np.array([float(by[s, method][f'{metric}_mean']) for s in states])
            sd = np.array([float(by[s, method][f'{metric}_sd']) for s in states])
            ax.plot(y, 'o-', c=color, label=method)
            ax.fill_between(np.arange(len(states)), np.maximum(.05, y-sd), y+sd, color=color, alpha=.09)
            ax.set(ylabel=f'{metric} (m)', yscale='log')
        axs[2].plot([float(cov[s, method]['ap_coverage']) for s in states], 'o-', c=color, label=method)
    axs[2].set(ylabel='Selected test AP observations', ylim=(-.02, .68))
    axs[2].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:
        ax.set(xticks=np.arange(len(states)), xticklabels=[LABELS[s] for s in states])
    axs[0].legend(fontsize=7, loc='upper left')
    fig.suptitle('Matched Local training and test · mean and seed SD')
    finish(fig, root/'position_and_coverage.png')


def learning(root, states, methods, seeds, data):
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.9), layout='constrained')
    epochs = np.arange(1, 101)
    for state, ax in zip(states, axs.flat):
        for method, color in zip(methods, COLORS):
            runs = [[float(row['h']) for row in csv_rows(Path(data[state, method, seed]['loss']))] for seed in seeds]
            mean, sd = np.mean(runs, axis=0), np.std(runs, axis=0, ddof=1)
            ax.plot(epochs, mean, color=color, label=method, lw=1.5)
            ax.fill_between(epochs, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.10)
        ax.set(title=LABELS[state], xlabel='Epoch', ylabel='Horizontal direction loss')
        ax.set_yscale('symlog', linthresh=.001)
    axs.flat[-1].set_axis_off()
    h, labels = axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(h, labels, loc='center', frameon=False)
    finish(fig, root/'direction_loss_curves.png')


def chart_figures(root, states, methods, seeds, data, ids, truth):
    draws = {}
    bottom, top = truth.min(axis=0), truth.max(axis=0)
    for k, r in data.items():
        with np.load(r['prediction'], allow_pickle=False) as p:
            np.testing.assert_array_equal(p['index'], ids)
            xy = p['xy']
        assert xy.shape == truth.shape and np.isfinite(xy).all()
        draws[k] = xy
        bottom = np.minimum(bottom, xy.min(axis=0))
        top = np.maximum(top, xy.max(axis=0))
    border = (top-bottom)*.04
    for state in states:
        fig, axs = plt.subplots(len(methods), len(seeds), figsize=(20, 12.5), layout='constrained', sharex=True, sharey=True)
        for i, (method, color) in enumerate(zip(methods, COLORS)):
            for j, seed in enumerate(seeds):
                ax = axs[i, j]
                draw = draws[state, method, seed]
                ax.scatter(*truth.T, c='#a7adb1', s=1, alpha=.55, linewidths=0, rasterized=True)
                ax.scatter(*draw.T, c=color, s=1, alpha=.60, linewidths=0, rasterized=True)
                ax.set(xlim=(bottom[0]-border[0], top[0]+border[0]), ylim=(bottom[1]-border[1], top[1]+border[1]),
                       aspect='equal', xticks=[], yticks=[])
                mde = float(data[state, method, seed]['MDE'])
                ax.text(.5, .02, f'{mde:.2f} m', ha='center', va='bottom', transform=ax.transAxes, fontsize=8)
                if i == 0:
                    ax.set_title(f'Seed {seed}', fontsize=9)
                if j == 0:
                    ax.set_ylabel(method, fontsize=8)
        fig.suptitle(f'{LABELS[state]} · direct charts · gray = reference · panel label = MDE')
        finish(fig, root/f'charts_{state}.png')


def panel_table(states, methods, by, coverage):
    cols = ('MDE', 'P95', 'TW', 'CT', 'KS', 'RD')
    head = ('噪声档', '方法', *cols, '镜像 / 种子', 'AP 覆盖')
    def line(items):
        return '| ' + ' | '.join(items) + ' |'
    rows = [line(head), line(['---']*len(head))]
    for state in states:
        for m in methods:
            r = by[state, m]
            values = []
            for k in cols:
                mu, sd = r[f'{k}_mean'], r[f'{k}_sd']
                digits = 2 if k in ('MDE','P95') else 3
                values.append(f'{float(mu):.{digits}f} ± {float(sd):.{digits}f}' if mu and sd else '—')
            rows.append(line([LABELS[state], m, *values, f"{r['mirrored']} / {r['seeds']}",
                              f"{float(coverage[state,m]['ap_coverage']):.2%}"]))
    return rows


def main():
    cfg = read_json(HERE/'config.json')
    root = HERE/cfg['output']
    decision = read_json(root/'pilot_decision.json')
    cuts = read_json(root/'frozen_thresholds.json')['cutoffs']
    states = cfg['conditions']
    pilot = csv_rows(root/'pilot_summary.csv')
    by_pilot = {(r['state'], r['method']): r for r in pilot}
    methods = list(dict.fromkeys(r['method'] for r in pilot))
    text = [
        '# S7-B1 低 SNR 方向约束恢复训练', '',
        '在 S6-C 的同档 Local 协议下，只替换 D2 的二值水平质量掩码。输入复用原 13 抽头 CIR 幅值特征，'
        '方向观测继续使用原 128 个子载波和 M2 六对等权融合。使用原网络、时间三元组采样和随 epoch 衰减的 Adam，'
        '损失为时间三元组损失加 5 倍水平余弦损失。每个 AP 观测等权。无合格观测时，方向损失为零。', '',
        '## 预先锁定的筛选方式', '',
        '- D2-U2 使用 R_sub ≥ 0.90 且 R_pair ≥ 0.80。',
        '- D2-S7A-Fixed 使用 S7-A 离线验证已经锁定的两个固定阈值。',
        '- Top 10%、20%、30%、50% 对每个噪声档在相同的 10,676 条训练记录上计算乘积分数分位点。'
        '固定切点应用于所有划分，保留率随数据变化。', '',
        '| 噪声档 | S7-A 固定门限 R_sub / R_pair | Top 10% | Top 20% | Top 30% | Top 50% |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for state in states:
        r = cuts[state]
        thresholds = ' | '.join(f'{r["product_cutoffs"][m]:.6f}' for m in methods[2:])
        text.append(f"| {LABELS[state]} | {r['fixed_r_sub']:.6f} / {r['fixed_r_pair']:.6f} | {thresholds} |")
    text.extend(['', '## 三种子验证', '',
                 'seed 10–12 用 10,676 条训练记录拟合，在 2,669 条验证记录上检查直接坐标误差。'
                 '扩展条件为 5 dB 和 0 dB 各有至少一个方案改善平均 MDE 和 P95，且每档至少两组配对种子同时改善这两个指标。'
                 '坐标只用于离线评价和验证集决策。', '',
                 '| 条件 | 原 U2 MDE / P95 (m) | 验证 MDE 最低的方案 | 验证 MDE / P95 (m) |',
                 '| --- | ---: | --- | ---: |'])
    for state in states:
        m = decision['selected_on_validation'][state]
        a, b = by_pilot[state, BASELINE], by_pilot[state, m]
        text.append(f"| {LABELS[state]} | {float(a['MDE_mean']):.2f} / {float(a['P95_mean']):.2f} | "
                    f"{m} | {float(b['MDE_mean']):.2f} / {float(b['P95_mean']):.2f} |")
    text.extend(['', '[逐种子验证](pilot_validation.csv) · [验证配对差值](pilot_paired_deltas.csv) · [扩展决定](pilot_decision.json)', ''])
    if not decision['expand']:
        text.append('本轮完成三种子验证，扩展条件未全部满足。')
        (root/'S7B1_REPORT.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
        return

    end = read_json(root/'evaluation_complete.json')
    assert end['rows'] == 300 and end['reused_s6c'] == 50 and not end['test_used_to_select']
    scores = csv_rows(root/'per_seed_metrics.csv')
    full = csv_rows(root/'summary.csv')
    by = {(r['state'], r['method']): r for r in full}
    data = {key(r): r for r in scores}
    coverage = {(r['state'], r['method']): r for r in csv_rows(root/'coverage.csv') if r['split']=='test'}
    seeds = cfg['formal_seeds']
    with np.load(root/'split_indices.npz', allow_pickle=False) as d:
        ids = d['test']
    base = read_json(HERE.parent/'S5B_joint_training/config.json')
    truth = np.load(Path(base['data_dir'])/'UE_pos.npy')[ids, :2]
    comparison(root, states, methods, by, coverage)
    learning(root, states, methods, seeds, data)
    chart_figures(root, states, methods, seeds, data, ids, truth)
    text.extend(['## 十种子正式测试', '',
                 '通过验证条件后，seed 10–19 使用原 13,345 条训练记录拟合，在原 3,336 条测试记录评价。'
                 '保留六组预设方法。50 个 U2 基线复用 S6-C 存档，核对切分、三元组首轮摘要、训练配置和模型重推坐标。'
                 '5 dB 和 0 dB 的 U2 方向掩码为空，存档复用了等价的 B1 权重。'
                 '定位误差使用输出坐标直接计算，镜像按与 S6-C 相同的全局手性判定。SD 为十个种子的样本标准差。', ''])
    text.extend(panel_table(states, methods, by, coverage))
    text.extend(['', '## 低 SNR 恢复及实测代价', ''])
    paired = csv_rows(root/'paired_deltas.csv')
    for state in ('snr5', 'snr0', 'measured'):
        m = decision['selected_on_validation'][state]
        for strategy in dict.fromkeys([FIXED, m]):
            a, b = by[state, BASELINE], by[state, strategy]
            delta = [r for r in paired if r['state']==state and r['method']==strategy]
            wins = sum(float(r['delta_MDE'])<0 and float(r['delta_P95'])<0 for r in delta)
            text.append(f"- **{LABELS[state]}，{strategy}**。MDE 从 {float(a['MDE_mean']):.2f} m 变为 {float(b['MDE_mean']):.2f} m，"
                        f"P95 从 {float(a['P95_mean']):.2f} m 变为 {float(b['P95_mean']):.2f} m。"
                        f"{wins}/{len(seeds)} 个配对种子同时改善 MDE 和 P95，镜像为 {b['mirrored']}/{len(seeds)}。")
    text.extend(['',
                 '0 dB 和 5 dB 为 S6-C 的标称加噪档。各档使用预先给定的噪声档标签与专属阈值，结果适用于本场景的同档加噪验证。', '',
                 '[正式逐种子结果](per_seed_metrics.csv) · [正式汇总](summary.csv) · [正式配对差值](paired_deltas.csv) · '
                 '[方向覆盖](coverage.csv) · [空方向 batch 统计](batch_health.csv)', '',
                 '[定位误差与覆盖率](position_and_coverage.png) · [方向损失](direction_loss_curves.png) · '
                 + ' · '.join(f'[{LABELS[s]} 图谱](charts_{s}.png)' for s in states)])
    (root/'S7B1_REPORT.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('Saved S7B1 report, loss curves and all unaligned graphs', flush=True)


if __name__ == '__main__':
    main()
