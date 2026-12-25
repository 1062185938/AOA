"""Plot the frozen-model recovery experiment and write its quantitative report."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


COLORS = ('#23344a', '#287d9e', '#c07b2b', '#af403e', '#13826d')
STYLES = ('-', '--', '-.', ':', '--')
ROW_NAMES = ('Local', 'Phase only', 'STO only', 'Phase + STO', 'AP STO recovery')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save(fig, path, dpi=166):
    fig.savefig(path, dpi=dpi, facecolor='white', bbox_inches='tight', pad_inches=.16)
    plt.close(fig)


def plot_grid(root, data, scores, rgb):
    truth, ap, xy = data['true_xy'], data['ap_xy'], data['xy']
    points = np.concatenate([truth, ap, xy.reshape(-1, 2)])
    limits = list(zip(points.min(axis=0)-.6, points.max(axis=0)+.6))
    all_metrics = {(s['method'], int(s['seed']), s['condition']): s for s in scores}
    seeds = data['seeds']
    for m, method in enumerate(data['methods']):
        for start in (0, 5):
            group = seeds[start:start+5]
            fig, axes = plt.subplots(5, 5, figsize=(14, 14), sharex=True, sharey=True)
            fig.subplots_adjust(left=.13, right=.98, bottom=.055, top=.85, wspace=.19, hspace=.14)
            fig.text(.13, .968, f'{method}  /  frozen Local weights', fontsize=25, fontweight='bold', color='#17283a')
            fig.text(.13, .938, f'Seeds {group[0]}–{group[-1]}  ·  3,336 stride5 test records  ·  raw absolute coordinates',
                     fontsize=11, color='#394b5c')
            fig.text(.13, .911, 'Color follows true UE position. Triangles mark APs. M = mirrored.',
                     fontsize=10, color='#53677b')
            truth_ax = fig.add_axes([.84, .897, .13, .081])
            truth_ax.scatter(*truth.T, s=2, c=rgb, alpha=.75, linewidths=0)
            truth_ax.scatter(*ap.T, s=10, marker='^', c='#17283a')
            truth_ax.set(xlim=limits[0], ylim=limits[1], aspect='equal', xticks=[], yticks=[])
            truth_ax.set_title('True test positions', fontsize=8)
            for i, c in enumerate(data['conditions']):
                for j, seed in enumerate(group):
                    a = axes[i, j]
                    a.scatter(*xy[m, start+j, i].T, c=rgb, s=3, alpha=.75, linewidths=0)
                    a.scatter(*ap.T, s=19, marker='^', color='#17283a', edgecolors='white', linewidths=.3, zorder=3)
                    a.set(xlim=limits[0], ylim=limits[1], aspect='equal')
                    a.xaxis.set_major_locator(MultipleLocator(5))
                    a.yaxis.set_major_locator(MultipleLocator(5))
                    a.tick_params(labelsize=8, length=2)
                    a.set_axisbelow(True)
                    a.grid(alpha=.23)
                    for spine in a.spines.values():
                        spine.set_color('#c8d2dc')
                    if i==0:
                        a.set_title(f'Seed {seed}', fontsize=11, fontweight='bold')
                    if j==0:
                        a.text(-.25, .5, f'{c}\n{ROW_NAMES[i]}', fontsize=9, color=COLORS[i], fontweight='bold',
                               ha='right', va='center', transform=a.transAxes)
                    r = all_metrics[method, int(seed), c]
                    mirror = '  M' if r['orientation']=='reflected' else ''
                    a.text(.97, .96, f"{float(r['MDE']):.2f} / {float(r['P95']):.2f} m{mirror}",
                           fontsize=8, ha='right', va='top', color='#963724' if mirror else '#273446',
                           transform=a.transAxes, bbox=dict(facecolor='white', alpha=.88, edgecolor='none', pad=2))
            fig.supxlabel('x (m)   ·   panel labels: MDE / P95', y=.026, fontsize=11)
            fig.supylabel('y (m)', x=.02, y=.45, fontsize=11)
            save(fig, root/f'charts_{method}_seeds{group[0]}_{group[-1]}.png', dpi=146)


def cdf(ax, values, name, color, style):
    x = np.sort(values.ravel())
    ax.plot(x, np.arange(1, len(x)+1)/len(x), lw=1.75, label=name, color=color, linestyle=style)


def plot_summary(root, data, f):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout='constrained')
    for mi, (ax, method) in enumerate(zip(axes, data['methods'])):
        for i, (name, color, style) in enumerate(zip(data['conditions'], COLORS, STYLES)):
            cdf(ax, data['error_m'][mi, :, i], name, color, style)
        ax.set(title=method, xlabel='Absolute position error (m)')
        ax.grid(alpha=.22)
    axes[0].set_ylabel('CDF')
    axes[1].legend(loc='lower right')
    save(fig, root/'position_cdf.png')
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.65), layout='constrained')
    totals = [next(r for r in f if r['condition']==s and r['split']=='test') for s in data['conditions']]
    for a, key, title, unit in zip(ax, ('normalized_feature_l2_mean', 'cir_retention', 'projection_mae_q1_deg'),
                                  ('Feature difference from R0', 'Energy in fixed CIR window', 'Direction error on Q1 observations'),
                                  ('Mean per-record L2', 'Mean fraction retained', 'Horizontal projection MAE (°)')):
        a.bar(data['conditions'], [float(r[key]) for r in totals], color=COLORS, width=.73)
        a.set(title=title, ylabel=unit)
        a.set_axisbelow(True)
        a.grid(axis='y', alpha=.22)
    save(fig, root/'feature_direction_comparison.png')


def report(root, cfg, pred, f, summaries, pairs):
    direction = {r['condition']: r for r in f if r['split']=='test'}
    by = {(r['method'], r['condition']): r for r in summaries}
    n = len(pred['seeds'])
    tests = len(pred['stride5_index'])
    text = [
        '# S5-E2 异步扰动恢复实验', '',
        f'采用 S5-D 的 16,681 条 stride5 记录和原来的 {tests:,} 条测试记录。'
        '固定 S5-D Local 的 P2 和 D2 各 10 个模型（seed 10–19），原样输出绝对坐标。'
        'R0 和 R3 逐样本重建的复数抽头及方向观测与 S5-D 归档逐值相同，因此复用 40 份既有预测。'
        'R1、R2、R4 共进行 60 份固定权重推理。两个方法的 seed 10 均重新核验了 R0、R3 的原始预测。', '',
        '| 条件 | 输入处理 |', '| --- | --- |',
        '| R0 | Local。各 AP 阵内相对校准，并使用本 AP 的公共 STO 校正。 |',
        '| R1 | 在 R0 上只加入 S5-D 保存的每个 AP 公共相位。 |',
        '| R2 | 在 R0 上只加入 S5-D 保存的每个 AP 公共 STO。 |',
        '| R3 | 在 R0 上同时注入相位与 STO，与 S5-D Async 完全相同。 |',
        '| R4 | 对 R3 的每条记录、每个 AP，利用该 AP 八通道的相邻频点共轭积估计相位斜率，补偿后做 IFFT 并取原 13 抽头。 |', '',
        'Local 的全频 CFR 从原始 TFRecords 重建。R4 的估计函数仅接收受扰 CSI 和频点索引。注入量用于构造测试条件，'
        '之后只在离线评价中与估计值比较。UE 真值只用于误差评价、镜像诊断和图谱着色。'
        '所有条件保留原本的同包配对及抽头窗口。', '',
        '## 方向与 CIR 特征', '',
        '下表是原测试集结果。归一化特征 L2 表示原模型 416 维输入相对 R0 的逐记录 L2 距离均值。'
        '水平投影角是阵列局部角。所有条件的 Q1 掩码逐记录逐 AP 一致。', '',
        '| 条件 | Q1 水平投影角 MAE | 方向余弦最大变化 | 原始幅度相对 L2 均值 | 归一化特征 L2 均值 | 13 抽头能量保留 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for c, r in direction.items():
        text.append(f"| {c} | {float(r['projection_mae_q1_deg']):.4f}° | {float(r['q_max_delta']):.2e} | "
                    f"{float(r['raw_amplitude_relative_l2_mean']):.3e} | {float(r['normalized_feature_l2_mean']):.3e} | "
                    f"{float(r['cir_retention']):.2%} |")
    text.extend(['',
                 f"R4 估计时偏与实际注入量的测试集 MAE 为 {float(direction['R4']['r4_sto_error_mae_samples']):.3e} 样点。"
                 '这项差值在补偿完成后单独计算。', '',
                 '## 固定权重定位', '',
                 '| 方法 | 条件 | MDE 均值 ± SD (m) | P95 均值 ± SD (m) | 镜像次数 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for method in cfg['methods']:
        for c in cfg['conditions']:
            r = by[method, c]
            text.append(f"| {method} | {c} | {float(r['MDE_mean']):.3f} ± {float(r['MDE_sd']):.3f} | "
                        f"{float(r['P95_mean']):.3f} ± {float(r['P95_sd']):.3f} | {r['mirror_count']}/{n} |")
    text.extend(['', '## 恢复效果', ''])
    for method in cfg['methods']:
        model = [r for r in pairs if r['method']==method and r['condition']=='R4']
        mean_delta = np.mean([float(r['MDE_delta_from_R0_m']) for r in model])
        max_delta = max(abs(float(r['MDE_delta_from_R0_m'])) for r in model)
        improve = sum(float(r['MDE_delta_from_R3_m'])<0 for r in model)
        async_mde = float(by[method, 'R3']['MDE_mean'])
        restored_mde = float(by[method, 'R4']['MDE_mean'])
        text.append(f'- **{method}** 的 MDE 从 R3 的 {async_mde:.3f} m 回到 R4 的 {restored_mde:.3f} m，'
                    f'{improve}/{n} 个配对种子改善。R4 相对 R0 的平均差为 {mean_delta:+.3e} m，'
                    f'单种子最大绝对差为 {max_delta:.3e} m。')
    text.extend(['',
                 '结果针对 S5-D 模拟的扰动模型。R0 已按 AP 内公共 STO 估计对齐，再叠加一个对同 AP 八通道完全相同的频域线性相位。'
                 'R4 可以从受扰信号估计该斜率并恢复窗口中的幅度分布。对于独立采集导致的丢包、记录错配、载波间干扰及其他超出该模型的失真，'
                 '本次没有可用于评价的数据。', '',
                 '[逐种子指标](per_seed_scores.csv) · [配对差值](paired_deltas.csv) · [方向和特征统计](feature_direction_summary.csv) · '
                 '[CDF](position_cdf.png) · [特征与方向图](feature_direction_comparison.png)', ''])
    for method in cfg['methods']:
        text.append(f'- {method} [seed 10–14](charts_{method}_seeds10_14.png) · [seed 15–19](charts_{method}_seeds15_19.png)')
    (root/'S5E2_REPORT.md').write_text('\n'.join(text)+'\n', encoding='utf-8')


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    data = load(root/'predictions.npz')
    scores = rows(root/'per_seed_scores.csv')
    summaries = rows(root/'summary.csv')
    f = rows(root/'feature_direction_summary.csv')
    pairs = rows(root/'paired_deltas.csv')
    replay = read_json(root/'replay_verification.json')
    assert len(scores)==100 and len(summaries)==10 and len(pairs)==100
    assert replay['models_trained']==0 and all(r['bitwise_match'] for r in replay['archive_replays'])
    assert len(replay['archive_replays'])==4
    s5b = read_json('../S5B_joint_training/config.json')
    truth = np.load(Path(s5b['data_dir'])/'UE_pos.npy')[:, :2]
    scaled = (truth-truth.min(axis=0))/np.maximum(np.ptp(truth, axis=0), 1e-6)
    rgb = np.column_stack((.15+.72*scaled, np.full(len(truth), .34)))[data['stride5_index']]
    plot_grid(root, data, scores, rgb)
    plot_summary(root, data, f)
    report(root, cfg, data, f, summaries, pairs)
    print('Verified 100 frozen evaluations and plotted all 100 charts', flush=True)


if __name__=='__main__':
    main()
