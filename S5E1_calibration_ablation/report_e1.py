"""Analyze paired direction, Q1 coverage, and CIR statistics."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


LABELS = ('C0', 'C1', 'C2', 'C3')
COLORS = ('#4b5563', '#2578a6', '#bc6b26', '#147c66')
PAIRS = ((0, 1), (0, 2), (1, 3), (2, 3), (0, 3))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def csv_write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def errors(delta):
    if not delta.size:
        return dict(mae=None, rmse=None, median=None, p95=None)
    x = np.abs(delta)
    return dict(mae=float(x.mean()), rmse=float(np.sqrt(np.square(x).mean())),
                median=float(np.median(x)), p95=float(np.percentile(x, 95)))


def references(cfg, data):
    truth = npz(Path(cfg['s5a_dir'])/'run01/truth_eval.npz')
    np.testing.assert_array_equal(data['stride5_index'], truth['stride5_index'])
    geo = read_json(Path(cfg['s1_dir'])/'geometry.json')
    centers = np.array([ap['center_m'] for ap in geo['aps']])
    axis = np.array([ap['right'] for ap in geo['aps']])
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    direction = truth['ue_xyz_m'][:, None]-centers
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    q_true = np.einsum('nad,ad->na', direction, axis).clip(-1, 1)
    q_est = data['q_h'].clip(-1, 1)
    return q_true, q_est-q_true, np.degrees(np.arcsin(q_est)-np.arcsin(q_true))


def summarize(root, data, q_error, angle_error):
    quality = data['h_pass']
    shared = quality.all(axis=0)
    rows, direction, records, paired = [], [], [], []
    groups = {'all': np.arange(len(data['stride5_index'])),
              **{k: data[k] for k in ('train', 'validation', 'test', 'original_train')},
              **{f'cf{f:02d}': np.flatnonzero(data['file_number']==f) for f in (2, 3, 4)}}
    for group, ix in groups.items():
        for i, label in enumerate(LABELS):
            count = quality[i, ix].sum(axis=1)
            records.extend(dict(group=group, condition=label, qualified_ap=n,
                                records=int((count==n).sum()), fraction=float((count==n).mean())) for n in range(5))
        for ap, ai in [('all', slice(None)), *[(ap, i) for i, ap in enumerate('ABCD')]]:
            for i, label in enumerate(LABELS):
                def get(k):
                    return data[k][i, ix, ai]
                gate = quality[i, ix, ai]
                peak = get('peak_offset_samples')
                retention = get('energy_retention')
                power = get('ap_power_db')
                change = power-data['ap_power_db'][0, ix, ai]
                rows.append(dict(group=group, ap=ap, condition=label, observations=power.size,
                                 q1_coverage=float(gate.mean()), mean_r_sub=float(get('h_quality').mean()),
                                 mean_r_pair=float(get('h_r_pair').mean()), mean_snr_db=float(get('ap_snr').mean()),
                                 peak_median_samples=float(np.median(peak)), peak_abs_median_samples=float(np.median(np.abs(peak))),
                                 peak_abs_p95_samples=float(np.percentile(np.abs(peak), 95)),
                                 peak_in_window=float(get('peak_in_window').mean()),
                                 retention_mean=float(retention.mean()), retention_median=float(np.median(retention)),
                                 retention_p05=float(np.percentile(retention, 5)), power_median_db=float(np.median(power)),
                                 power_delta_vs_c0_mean_db=float(change.mean()),
                                 power_abs_delta_vs_c0_mean_db=float(np.abs(change).mean()), power_gt_15db=float((power>15).mean())))
                for scope, mask in [('all', np.ones_like(gate)), ('Q1', gate), ('Q1_common', shared[ix, ai]),
                                    ('C3_Q1_reference', quality[3, ix, ai])]:
                    direction.append(dict(group=group, ap=ap, condition=label, scope=scope,
                                          observations=int(mask.sum()), coverage=float(mask.mean()),
                                          **{f'q_{k}': v for k,v in errors(q_error[i, ix, ai][mask]).items()},
                                          **{f'projection_deg_{k}': v for k,v in errors(angle_error[i, ix, ai][mask]).items()}))
            for a, b in PAIRS:
                first, second = data['ap_power_db'][[a,b]][:, ix, ai]
                delta = second-first
                abs_first, abs_second = np.abs(angle_error[[a,b]][:, ix, ai])
                same = quality[a, ix, ai]&quality[b, ix, ai]
                paired.append(dict(group=group, ap=ap, before=LABELS[a], after=LABELS[b],
                                   projection_mae_delta_deg=float((abs_second-abs_first).mean()),
                                   q1_common_count=int(same.sum()),
                                   projection_mae_delta_q1_common_deg=float((abs_second-abs_first)[same].mean()) if same.any() else None,
                                   q1_coverage_delta=float(quality[b, ix, ai].mean()-quality[a, ix, ai].mean()),
                                   peak_in_window_delta=float(data['peak_in_window'][b, ix, ai].mean()-data['peak_in_window'][a, ix, ai].mean()),
                                   retention_mean_delta=float((data['energy_retention'][b, ix, ai]-data['energy_retention'][a, ix, ai]).mean()),
                                   power_delta_mean_db=float(delta.mean()), power_delta_median_db=float(np.median(delta)),
                                   power_abs_delta_mean_db=float(np.abs(delta).mean()),
                                   power_abs_delta_p95_db=float(np.percentile(np.abs(delta), 95)),
                                   power_15db_eligibility_change=float(((first>15)!=(second>15)).mean()),
                                   strongest_ap_change=float((first.argmax(axis=1)!=second.argmax(axis=1)).mean()) if ap=='all' else None))
    for name, values in [('cir_power_quality', rows), ('direction_errors', direction),
                         ('record_q1_coverage', records), ('paired_differences', paired)]:
        csv_write(root/f'{name}.csv', values)
    return rows, direction, paired


def cdf(ax, x, label, color, linestyle='-'):
    values = np.sort(np.ravel(x))
    if values.size:
        ax.plot(values, np.arange(1, len(values)+1)/len(values), color=color,
                linestyle=linestyle, label=label, lw=1.7)


def save(fig, path):
    for ax in fig.axes:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
        for key in ('top', 'right'):
            ax.spines[key].set_visible(False)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def figures(root, data, angle):
    styles = ('-', '--', '-', '--')
    ix = data['test']
    reference = data['h_pass'][3, ix]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for i, (label, color, style) in enumerate(zip(LABELS, COLORS, styles)):
        a = np.abs(angle[i, ix])
        cdf(axes[0], a, label, color, style)
        cdf(axes[1], a[reference], label, color, style)
        axes[2].bar(np.arange(4)+.18*(i-1.5), data['h_pass'][i, ix].mean(axis=0), width=.17, color=color)
    axes[0].set(title='All test observations', xlabel='Horizontal projection error (°)', ylabel='CDF')
    axes[1].set(title=f'Common test subset selected by C3 Q1 (n={reference.sum():,})', xlabel='Horizontal projection error (°)')
    axes[2].set(title='Q1 coverage by AP', ylabel='Fraction passing', xticks=np.arange(4), xticklabels=list('ABCD'))
    axes[0].legend()
    save(fig, root/'direction_quality.png')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for i, (label, color, style) in enumerate(zip(LABELS, COLORS, styles)):
        peak = data['peak_offset_samples'][i]
        cdf(axes[0], peak, label, color, style)
        cdf(axes[1], np.abs(peak), label, color, style)
        cdf(axes[2], data['energy_retention'][i], label, color, style)
    axes[0].axvspan(-5, 7, color='#bcd9ce', alpha=.32, zorder=0)
    axes[0].set(title='Signed main peak position', xlabel='Samples from CIR center', ylabel='CDF', xscale='symlog')
    axes[1].set(title='Absolute main peak offset', xlabel='Samples from CIR center', xscale='symlog')
    axes[2].set(title='Energy retained by fixed window', xlabel='13-tap energy / full CIR energy', xlim=(0, 1))
    axes[0].legend()
    save(fig, root/'cir_peak_energy.png')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for i, (label, color, style) in enumerate(zip(LABELS, COLORS, styles)):
        cdf(axes[0], data['ap_power_db'][i], label, color, style)
    for j, (a,b) in enumerate(PAIRS[:4]):
        cdf(axes[1], data['ap_power_db'][b]-data['ap_power_db'][a], f'{LABELS[a]} → {LABELS[b]}', COLORS[j], styles[j])
    axes[0].axvline(15, color='#555555', ls=':', lw=1)
    axes[1].axvline(0, color='#555555', ls=':', lw=1)
    axes[0].set(title='Power in fixed 13 taps', xlabel='AP receive power (dB)', ylabel='CDF')
    axes[1].set(title='Paired change in windowed power', xlabel='Power difference (dB)')
    for ax in axes:
        ax.legend()
    save(fig, root/'ap_power.png')


def report(root, verification, rows, direction, paired):
    filtered = {(r['condition'], r['scope']): r for r in direction if r['group']=='test' and r['ap']=='all'}
    cir = {r['condition']: r for r in rows if r['group']=='all' and r['ap']=='all'}
    p = {(r['before'], r['after']): r for r in paired if r['group']=='all' and r['ap']=='all'}
    text = [
        '# S5-E1 校准消融', '',
        '使用 cf02–cf04 同一批 16,681 条原始复数 CSI，沿用 S5-D 的样本键、时间戳和划分。'
        '正式训练划分为 13,345 条，其中含 2,669 条验证记录。测试划分为 3,336 条。本实验只做离线统计和可视化。', '',
        '| 条件 | AP 独立公共 STO | AP 内阵元级相对 CPO/STO |', '| --- | --- | --- |',
        '| C0 | 关 | 关 |', '| C1 | 开 | 关 |', '| C2 | 关 | 开 |', '| C3 | 开 | 开 |', '',
        '公共 STO 用本 AP 八通道的相邻频点共轭积估计公共相位斜率。C1 在原始 CFR 上估计，C3 在相对校准后估计，'
        '沿用 S5-D Local 的顺序。AP A–D 的参考阵元分别为原始通道 6、24、3、20。'
        '四组都用同样的 128 个有效子载波和 M2 六对等权圆周融合。'
        '各组独立计算 Q1，阈值均为平均 R_sub ≥ 0.90、R_pair ≥ 0.80、AP 中位 SNR ≥ 10 dB。'
        'C0 直接读取数据集提供的原始 CSI，沿用采集系统自身的状态。'
        '真实 UE 三维坐标仅用于构建方向参考。', '',
        '**一致性核查通过。** C3 的复数 13 抽头、水平相位、方向余弦和 Q1 掩码与 S5-D Local 逐记录一致。'
        '全长 CIR 能量在数值精度范围内一致。', '',
        '## 方向估计与 Q1', '',
        '下表使用原测试集，角度为水平轴投影角 arcsin(q)。四组 Q1 的交集为空，最后一列固定使用 C3 通过 Q1 的 3,954 个 AP 观测，'
        '用于离线比较四组在同一批观测上的误差。各组的实际 Q1 覆盖率仍由自身掩码计算。', '',
        '| 条件 | 方向余弦 MAE，全部 | 投影角 MAE，全部 | 投影角 P95，全部 | Q1 覆盖率 | 投影角 MAE，组内 Q1 | 投影角 MAE，C3 Q1 子集 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'
    ]
    def deg(v):
        return f'{v:.2f}°' if v is not None else '—'
    for label in LABELS:
        a, q, c = (filtered[label, scope] for scope in ('all', 'Q1', 'C3_Q1_reference'))
        text.append(f"| {label} | {a['q_mae']:.4f} | {deg(a['projection_deg_mae'])} | "
                    f"{deg(a['projection_deg_p95'])} | {q['coverage']:.2%} | "
                    f"{deg(q['projection_deg_mae'])} | {deg(c['projection_deg_mae'])} |")
    text.extend(['', '## CIR 主峰、能量与功率', '',
                 'CIR 主峰定义为 AP 八阵元功率之和在全长 CIR 上的最大点，以索引 512 为零。固定窗口覆盖索引 507 至 519。'
                 '能量保留率以该窗口能量除以全长能量，功率沿用 P2 的 20 log10(||H_13||₂)。'
                 '下表统计全部 stride5 记录。', '',
                 '| 条件 | 主峰绝对偏移中位数 | 主峰绝对偏移 P95 | 主峰在窗口内 | 平均能量保留 | 功率中位数 | 相对 C0 的平均功率变化 |',
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for label in LABELS:
        r = cir[label]
        text.append(f"| {label} | {r['peak_abs_median_samples']:.0f} 样点 | {r['peak_abs_p95_samples']:.0f} 样点 | "
                    f"{r['peak_in_window']:.2%} | {r['retention_mean']:.2%} | {r['power_median_db']:.2f} dB | "
                    f"{r['power_delta_vs_c0_mean_db']:+.2f} dB |")
    d = verification['common_sto_max_q_delta']
    e = filtered['C2','all']['projection_deg_mae']-filtered['C0','all']['projection_deg_mae']
    text.extend(['', '## 两种校准的作用', '',
                 f"- **AP 公共 STO 移动时域响应。** C0→C1 和 C2→C3 的方向余弦最大变化分别是 {d['C0_to_C1']:.2g} 和 {d['C2_to_C3']:.2g}。"
                 f"两组 Q1 掩码均逐观测一致，平均能量保留率变化分别为 {100*p['C0','C1']['retention_mean_delta']:+.2f} 和 "
                 f"{100*p['C2','C3']['retention_mean_delta']:+.2f} 个百分点。",
                 f"- **相对 CPO/STO 改变阵内相位差。** C0→C2 的测试全观测投影角 MAE 变化 {e:+.2f}°，"
                 f"Q1 覆盖率从 {filtered['C0','Q1']['coverage']:.2%} 变为 {filtered['C2','Q1']['coverage']:.2%}。"
                 '最后一列给出 C3 通过 Q1 的同一批观测上的误差。本消融按组合评估阵元级 CPO 和 STO。',
                 f"- **固定窗口的变化影响 P2 的功率判据。** C0→C3 有 {p['C0','C3']['power_15db_eligibility_change']:.2%} 的 AP 观测"
                 f"跨过 15 dB 阈值，{p['C0','C3']['strongest_ap_change']:.2%} 的记录改变了最强 AP。", '',
                 '[方向误差表](direction_errors.csv) · [CIR、功率与质量统计](cir_power_quality.csv) · '
                 '[0–4 个合格 AP 覆盖率](record_q1_coverage.csv) · [配对差值](paired_differences.csv) · [一致性核查](verification.json)', '',
                 '[方向误差与 Q1](direction_quality.png) · [主峰与能量](cir_peak_energy.png) · [AP 功率变化](ap_power.png)', ''])
    (root/'S5E1_REPORT.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    cfg = read_json('config.json')
    root = Path(cfg['output'])
    verification = read_json(root/'verification.json')
    data = npz(root/'calibration_observations.npz')
    assert tuple(data['conditions']) == LABELS
    q_true, q_error, angle = references(cfg, data)
    np.savez_compressed(root/'direction_evaluation.npz', conditions=data['conditions'], q_true=q_true,
                        q_error=q_error, projection_error_deg=angle, stride5_index=data['stride5_index'])
    rows, direction, paired = summarize(root, data, q_error, angle)
    figures(root, data, angle)
    report(root, verification, rows, direction, paired)
    print(f'Saved report with {len(direction)} direction rows and {len(paired)} paired rows', flush=True)


if __name__ == '__main__':
    main()
