"""Evaluate and report the fixed AP clock stress test."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from train_async import BASE, archive_path
from train_s5b import read_json, read_npz, write_csv, write_json
from evaluate_s5b import Evaluator, POSITION, STRUCTURE, position_scores


def error_scores(values):
    return dict(mae=float(np.abs(values).mean()), rmse=float(np.sqrt(np.square(values).mean())),
                median=float(np.median(np.abs(values))), p95=float(np.percentile(np.abs(values), 95)))


def direction_scores(root, ev):
    original = read_npz(Path(ev.cfg['s5a_dir']) / 'run01/observations.npz')
    data = {'aligned': original, **{s: read_npz(root / s / 'horizontal.npz') for s in ('local', 'async')}}
    xyz = read_npz(Path(ev.cfg['s5a_dir']) / 'run01/truth_eval.npz')['ue_xyz_m']
    direction = xyz[:, None] - ev.ap
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    truth = np.einsum('nad,ad->na', direction, ev.axes[:, 0]).clip(-1, 1)
    truth_angle = np.degrees(np.arcsin(truth))
    test = np.zeros(len(xyz), bool)
    test[ev.ids] = True
    rows = []
    for state, obs in data.items():
        q = obs['q_h'].clip(-1, 1)
        angle = np.degrees(np.arcsin(q))
        for split, selected in [('all', ~np.zeros_like(test)), ('test', test)]:
            for name, aps in [('all', slice(None)), *[(ap, i) for i, ap in enumerate('ABCD')]]:
                gate = obs['h_pass'][selected, aps]
                for scope, mask in [('all', np.ones_like(gate)), ('Q1', gate)]:
                    a = (angle-truth_angle)[selected, aps][mask]
                    d = (q-truth)[selected, aps][mask]
                    shift = (q-data['local']['q_h'])[selected, aps][mask]
                    dphi = np.angle(np.exp(1j*(obs['phase_h']-data['local']['phase_h'])))
                    rows.append(dict(state=state, split=split, AP=name, scope=scope, observations=len(a),
                                     coverage=float(mask.mean()),
                                     **{f'q_{k}': v for k,v in error_scores(d).items()},
                                     **{f'projection_deg_{k}': v for k,v in error_scores(a).items()},
                                     q_delta_from_local_max=float(np.abs(shift).max()),
                                     phase_delta_from_local_deg_max=float(np.degrees(np.abs(dphi[selected, aps][mask]).max()))))
    write_csv(root / 'direction_scores.csv', rows)
    return rows


def orientation(xy, truth):
    if not np.isfinite(xy).all():
        return 'undefined'
    centered = xy.astype(np.float64) - xy.mean(axis=0, dtype=np.float64)
    cov = centered.T @ (truth - truth.mean(axis=0))
    singular = np.linalg.svd(cov, compute_uv=False)
    if singular[0] <= 0 or singular[1] / singular[0] <= 1e-8:
        return 'undefined'
    return 'reflected' if np.linalg.det(cov) < 0 else 'same'


def evaluate(root, config, plan, ev):
    all_results, all_errors = [], {}
    for state in ('aligned', 'local', 'async', 'aligned_to_local', 'aligned_to_async', 'local_to_async'):
        for method in config['methods']:
            errors = []
            for seed in config['seeds']:
                if state == 'aligned':
                    path = archive_path(plan, method, seed)
                    out = read_json(path / 'test_base.json')
                elif state in ('local', 'async'):
                    path = root / state / 'formal' / method / f'seed{seed}'
                    old_status = read_json(archive_path(plan, method, seed) / 'train_status.json')
                    status = read_json(path / 'train_status.json')
                    assert all(status[k] == old_status[k] for k in
                               ('epoch1_triplets_sha256', 'epochs_completed', 'steps', 'seed',
                                'base', 'direction', 'quality', 'lambda_h', 'lambda_v'))
                    assert not status['nonfinite']
                    assert (path / 'model.pth').stat().st_size > 0
                    with (path / 'loss.csv').open() as stream:
                        loss = list(csv.DictReader(stream))
                    assert len(loss) == old_status['epochs_completed']
                    components = np.array([[float(r[k]) for k in ('triplet', 'bilateration', 'box', 'h', 'v')]
                                           for r in loss])
                    b = int(status['base'] == 'P2')
                    np.testing.assert_allclose(
                        components @ [1, b, b, status['lambda_h'], status['lambda_v']],
                        [float(r['total']) for r in loss], rtol=1e-5, atol=1e-6)
                    out = ev.result(path, 'position')
                else:
                    path = root / 'frozen' / state / method / f'seed{seed}'
                    out = dict.fromkeys((*STRUCTURE, 'collapsed'))
                pred = read_npz(path / 'prediction.npz')
                np.testing.assert_array_equal(pred['index'], ev.ids)
                xy = pred['xy']
                error = np.linalg.norm(xy-ev.truth, axis=-1)
                position = position_scores(error)
                if state in ('aligned', 'local', 'async'):
                    for key in POSITION:
                        np.testing.assert_allclose(position[key], out[key], rtol=1e-6)
                else:
                    np.savez_compressed(path / 'test_absolute.npz', **pred, true_xy=ev.truth, position_error_m=error)
                errors.append(error)
                all_results.append(dict(state=state, method=method, seed=seed, **position,
                                        **{k: out[k] for k in STRUCTURE}, collapsed=out['collapsed'],
                                        orientation=orientation(xy, ev.truth)))
            all_errors[state, method] = np.stack(errors)
            print(f'Scored {state}/{method}: {len(errors)} seeds', flush=True)
    write_csv(root / 'per_seed_scores.csv', all_results)
    return all_results, all_errors


def summaries(root, all_results, methods, seeds):
    keys = (*POSITION, *STRUCTURE)
    summary = []
    for state, method in dict.fromkeys((r['state'], r['method']) for r in all_results):
        group = [r for r in all_results if r['state'] == state and r['method'] == method]
        row = dict(state=state, method=method, count=len(group),
                   mirror_count=sum(r['orientation'] == 'reflected' for r in group),
                   collapse_count=sum(r['collapsed'] for r in group) if group[0]['collapsed'] is not None else None)
        for key in keys:
            x = [r[key] for r in group if r[key] is not None]
            row[f'{key}_mean'] = float(np.mean(x)) if x else None
            row[f'{key}_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else None
        summary.append(row)
    pairs = []
    by = {(r['state'], r['method'], r['seed']): r for r in all_results}
    contrasts = [(a, b, m, m) for a, b in [('aligned', 'local'), ('aligned', 'async'), ('local', 'async'),
                                            ('local', 'local_to_async'), ('local_to_async', 'async'),
                                            ('aligned_to_local', 'aligned_to_async')] for m in methods]
    contrasts += [(s, s, 'P2', m) for s in ('aligned', 'local', 'async') for m in ('D2', 'D6')]
    for a, b, ma, mb in contrasts:
        for seed in seeds:
            r, s = by[a, ma, seed], by[b, mb, seed]
            pairs.append(dict(from_state=a, to_state=b, from_method=ma, to_method=mb, seed=seed,
                              **{k: s[k]-r[k] if s[k] is not None and r[k] is not None else None for k in keys}))
    write_csv(root / 'summary.csv', summary)
    write_csv(root / 'paired_deltas.csv', pairs)
    return summary, pairs


def figures(root, errors, rows, methods):
    fig, axs = plt.subplots(1, len(methods), figsize=(12, 4), sharey=True)
    for m, ax in zip(methods, axs):
        for state, style in [('aligned', '--'), ('local', '-'), ('async', '-'), ('local_to_async', ':')]:
            e = np.sort(errors[state, m].ravel())
            ax.plot(e, np.arange(1, len(e)+1)/len(e), style, label=state)
        ax.set(xlabel='Absolute error (m)', title=m, xlim=(0, None))
        ax.grid(alpha=.25)
    axs[0].set_ylabel('CDF')
    axs[-1].legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(root / 'position_cdf.png', dpi=180)
    plt.close(fig)
    index = np.arange(10)
    fig, axs = plt.subplots(1, len(methods), figsize=(12, 4), sharey=True)
    for m, ax in zip(methods, axs):
        for s in ('local', 'async', 'local_to_async'):
            y = [r['MDE'] for r in rows if r['state'] == s and r['method'] == m]
            ax.plot(index+10, y, marker='o', label=s)
        ax.set(title=m, xlabel='Seed')
        ax.grid(alpha=.25)
    axs[0].set_ylabel('MDE (m)')
    axs[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / 'paired_seed_mde.png', dpi=180)
    plt.close(fig)


def report(root, summary, pairs, directions):
    prep = read_json(root / 'preparation.json')
    feature = read_json(root / 'input_change.json')['local_to_async']
    cfg = read_json(Path('config.json'))
    p = 1e9 / prep['bandwidth_hz']
    delay = read_npz(root / 'perturbations.npz')['delay_samples']
    text = [
        '# S5-D · AP 间独立相位与采样时延模拟', '',
        '在 cf02–cf04 的原 stride5 上评估 P2、D2、D6。原划分包含 13,345 条正式训练记录和 3,336 条测试记录。'
        '每组使用 seed 10–19，网络、损失超参数、初始化规则、三元组采样与 S5-B 一致。'
        '原 S5-B 结果来自归档模型。两个新输入条件各完成 30 次训练。所有定位结果直接使用输出坐标。', '',
        '## 输入条件', '',
        '- Aligned 使用原 S5-B 归档输入和模型。P2 对照采用相同的批量训练后端。',
        '- Local 从原始复数 CSI 重建。逐文件从每个阵元的官方 CPO/STO 减去本 AP 的参考阵元系数，再由本 AP 八通道独立估计公共相位斜率，裁剪原来的 13 个 CIR 抽头。',
        '- Async 从 Local 的复数频域 CSI 加入每包每 AP 独立均匀相位，再加入每文件每 AP 独立初始采样时偏、线性漂移和每包抖动。'
        f'初始偏移在 ±{cfg["initial_sto_half_range_samples"]:g} 样点内均匀抽取，文件内漂移在 ±{cfg["drift_half_range_samples"]:g} 样点内均匀抽取，'
        f'高斯抖动标准差 {cfg["jitter_sd_samples"]:g} 样点并截断于 ±{cfg["jitter_clip_samples"]:g} 样点。'
        f'1 样点约 {p:.2f} ns。实际注入范围 {delay.min():.2f} 到 {delay.max():.2f} 样点。此后直接沿用相同的 13 抽头窗口。',
        '- Local → Async 固定 Local 模型权重，仅替换测试输入。该组衡量部署时钟条件变化造成的影响。',
        '- 所有条件保留同包配对与原时间顺序。本实验模拟有效 CSI 上的 AP 级公共相位和残余采样时偏。丢包、包关联错误、载波偏移引起的载波间干扰以及采样率偏差造成的 OFDM 波形失真超出该模型。', '',
        '## 训练', '',
        '| 方法 | 损失 |', '| --- | --- |',
        '| P2 | 时间三元组 + 双边定位 + LoS 边界框 |',
        '| D2 | 时间三元组 + 5 × 质量筛选水平余弦损失 |',
        '| D6 | P2 + 2 × 质量筛选水平圆周相位损失 |', '',
        '各模型使用 100 轮、每轮 134 步、batch size 100，沿用原优化器和学习率调度。'
        'P2 和 D6 使用各自场景的 13 抽头复数 CIR 计算 AP 接收功率。D2 和 D6 分别使用各自场景重算的方向余弦和相位。'
        '真实位置用于离线评价。', '',
        '## 方向估计', '',
        '方向评价沿用 S4 的实际 128 子载波和 M2 六对等权融合。水平投影角为 arcsin(q)，以真实三维 UE 方向在阵列水平轴上的投影为参考。',
        '', '| 条件 | 测试筛选 | 方向余弦 MAE | 水平投影角 MAE | 水平投影角 P95 | 观测覆盖率 |',
        '| --- | --- | ---: | ---: | ---: | ---: |'
    ]
    for r in directions:
        if r['split'] == 'test' and r['AP'] == 'all':
            text.append(f"| {r['state']} | {r['scope']} | {r['q_mae']:.6f} | {r['projection_deg_mae']:.4f}° | "
                        f"{r['projection_deg_p95']:.4f}° | {r['coverage']:.2%} |")
    text.extend(['',
                 f"Async 对 Local 的最大方向余弦变化为 {prep['max_delta_q']:.3g}。水平质量掩码逐记录逐 AP 一致。"
                 f"异步扰动造成 AP 接收功率平均绝对变化 {feature['mean_abs_power_delta_db']:.3f} dB，"
                 f"最强 AP 改变比例为 {feature['strongest_ap_change']:.2%}。", '',
                 '## 绝对坐标定位', '',
                 '| 条件 | 方法 | MDE 均值 ± SD (m) | P95 均值 ± SD (m) | 镜像次数 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for r in summary:
        if r['state'] not in ('aligned', 'local', 'async', 'local_to_async'):
            continue
        text.append(f"| {r['state']} | {r['method']} | {r['MDE_mean']:.3f} ± {r['MDE_sd']:.3f} | "
                    f"{r['P95_mean']:.3f} ± {r['P95_sd']:.3f} | {r['mirror_count']}/10 |")
    text.extend(['', '### 十种子配对变化', '', '| 比较 | 方法 | ΔMDE (m) | ΔP95 (m) | MDE 上升种子数 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for state in ('async', 'local_to_async'):
        for method in cfg['methods']:
            rr = [r for r in pairs if r['from_state']=='local' and r['to_state']==state and r['from_method']==method]
            assert len(rr)==10
            mde = np.array([r['MDE'] for r in rr])
            p95 = np.array([r['P95'] for r in rr])
            text.append(f'| {state} − local | {method} | {mde.mean():+.3f} ± {mde.std(ddof=1):.3f} | '
                        f'{p95.mean():+.3f} ± {p95.std(ddof=1):.3f} | {(mde>0).sum()}/10 |')
    text.extend(['', '[逐种子定位 CSV](per_seed_scores.csv) · [逐种子配对差值](paired_deltas.csv) · '
                 '[方向评价 CSV](direction_scores.csv) · [定位 CDF](position_cdf.png) · [逐种子图](paired_seed_mde.png) · '
                 '[训练配置和对齐核查](locked_design.json) · [扰动与预处理核查](preparation.json)', ''])
    (root / 'S5D_REPORT.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--direction-only', action='store_true')
    options = args.parse_args()
    config = read_json(Path('config.json'))
    root = Path(config['output'])
    cfg = read_json(BASE / 'config.json')
    for key in ('legacy_dir', 's5a_dir', 'data_dir'):
        cfg[key] = str((BASE / cfg[key]).resolve())
    ev = Evaluator(cfg, BASE / 'run01')
    directions = direction_scores(root, ev)
    if options.direction_only:
        return
    assert read_json(root / 'training_complete.json')['models'] == 60
    plan = read_json(BASE / 'run01/selected_plan.json')
    rows, errors = evaluate(root, config, plan, ev)
    summary, pairs = summaries(root, rows, config['methods'], config['seeds'])
    figures(root, errors, rows, config['methods'])
    report(root, summary, pairs, directions)
    assert len(rows) == 180
    write_json(root / 'verified.json', dict(new_training_runs=60, archived_runs=30, frozen_evaluations=90,
                                            records=3336, seeds=config['seeds'], raw_output=True))


if __name__ == '__main__':
    main()
