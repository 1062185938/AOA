"""Write the comparison report and plots for the SNR-blind study."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from prepare_s7b2 import BASE, HERE, csv_write, read_json, read_npz
from evaluate_s7b1 import csv_rows, key
from report_s7b1 import chart_figures, COLORS, finish, LABELS


LABELS.update(mixed_packet='Mixed packet SNR', independent_ap='Independent AP SNR')
ZH = {'mixed_packet':'混合 SNR', 'independent_ap':'AP 独立 SNR'}


def outcomes(root, methods, states, summary, cover):
    fig, axes = plt.subplots(2, 3, figsize=(12.3,6.8), layout='constrained')
    for row,state in zip(axes,states):
        for j, ax in enumerate(row):
            if j==2:
                metric = [float(cover[state,m]['ap_coverage']) for m in methods]
                ax.set(ylabel='AP coverage')
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                sd = None
            else:
                k = ('MDE','P95')[j]
                metric = [float(summary[state,m][f'{k}_mean']) for m in methods]
                sd = [float(summary[state,m][f'{k}_sd']) for m in methods]
                ax.set(ylabel=f'{k} (m)')
            ax.bar(methods,metric,yerr=sd,color=COLORS[:len(methods)],capsize=2)
            ax.tick_params(axis='x', labelrotation=30, labelsize=8)
            ax.set_title(LABELS[state])
    finish(fig,root/'position_and_coverage.png')


def region_plot(root, states, methods, cells, truth, cfg):
    fig, axes = plt.subplots(len(states),len(methods),figsize=(2.5*len(methods),5.9),layout='constrained',
                             sharex=True,sharey=True)
    w = cfg['region_m']
    lo, hi = truth.min(axis=0)-1,truth.max(axis=0)+1
    for state,row in zip(states,axes):
        for m,ax in zip(methods,row):
            grid = [c for c in cells if c['state']==state and c['method']==m]
            box = [Rectangle((float(c['x_m'])-w/2,float(c['y_m'])-w/2),w,w) for c in grid]
            colors = np.ma.array([float(c['accurate_ge2']) for c in grid],
                                 mask=[int(c['records'])<cfg['region_min_records'] for c in grid])
            p = PatchCollection(box,cmap='YlGnBu',edgecolor='#d9dfdf',linewidth=.5)
            p.set_array(colors)
            p.set_clim(0,1)
            ax.add_collection(p)
            ax.scatter(*truth.T,c='#242f37',s=.6,alpha=.25,linewidths=0)
            ax.set(title=f'{LABELS[state]}\n{m}',aspect='equal',xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]))
    fig.colorbar(p,ax=axes,label='Records with ≥2 selected APs and projection error ≤10°',shrink=.8)
    finish(fig,root/'spatial_coverage.png')


def main():
    cfg = read_json(HERE/'config.json')
    root = HERE/cfg['output']
    decision = read_json(root/'selection.json')
    end = read_json(root/'evaluation_complete.json')
    assert not decision['test_used'] and not end['test_used_for_selection']
    states = cfg['conditions']
    methods = list(decision['formal'])
    params = read_json(root/'candidate_parameters.json')
    summary = {(x['state'],x['method']):x for x in csv_rows(root/'summary.csv')}
    cover = {(x['state'],x['method']):x for x in csv_rows(root/'coverage.csv') if x['split']=='test'}
    cells = csv_rows(root/'spatial_coverage.csv')
    pair = csv_rows(root/'paired_summary.csv')
    ids = read_npz(root/'split_indices.npz')['test']
    truth = np.load(Path(read_json(BASE/'config.json')['data_dir'])/'UE_pos.npy')[ids,:2]
    scored = {key(r):r for r in csv_rows(root/'per_seed_metrics.csv')}
    outcomes(root,methods,states,summary,cover)
    region_plot(root,states,methods,cells,truth,cfg)
    chart_figures(root,states,methods,cfg['formal_seeds'],scored,ids,truth)
    lines = [
        '# S7-B2 不依赖已知 SNR 的方向观测筛选', '',
        '两种条件复用 S6-C 的原记录、AP 顺序、Local 预处理、M2 六对等权方向和 13 抽头特征。'
        '同一条记录的混合 SNR 组四个 AP 共用一档，AP 独立组为四个 AP 独立抽档。'
        '档位从实测、15、10、5、0 dB 等概率抽取。实测项保留原噪声，其他项保留 S6-C 的标称新增 AWGN。'
        '复用预处理产物在 AP 层拼装，因为 STO 和 CIR 提取按 AP 局部计算，四个 AP 的目标方向独立计算。'
        '两种条件在同一条记录、AP、档位相同时配对使用相同波形。结果描述这两种合成混合方案。','',
        '原网络与损失保持一致，时间三元组权重为 1，水平余弦方向损失权重为 5。'
        '采用原 10,676 / 2,669 / 3,336 划分。seed 10–12 用训练子集拟合，仅用验证集锁定方案。'
        '正式实验用原完整的 13,345 条训练记录和 seed 10–19，匹配原三元组顺序，按模型输出直接评价绝对坐标。'
        'S7-B1 的同档历史结果作为背景参照。混合输入与历史同档输入不同，重新配对训练各组对照。','',
        '## 筛选方案和验证集选择','',
        '- U2 固定使用 R_sub ≥0.90、R_pair ≥0.80。统一固定门限在 S7-A L25、L50 和两者组合中统一验证选择。',
        '- Top 50% 用两种噪声条件的训练记录合并后对 R_sub × R_pair 拟合中位数，冻结后逐观测筛选。',
        '- 自适应方法使用四个 AP 的 R_sub 中位数。按训练样本的两个三分位数将记录分成三个质量区间，'
        '在区间内对 R_sub × R_pair 拟合条件分位点。两种条件共享同一个查询表，每条记录可以单独筛选。',
        '- 最低质量门限组同时施加全局乘积分数下限，候选取自训练池的第 25、40 百分位。',
        '- S7-A 参考组对每个 AP 使用该观测实际分配档的 S7-A 门限。它是唯一使用真实档位的方法。'
        '噪声档也用于分层报告。', '',
        '| 方法 | 验证锁定候选 | 两种条件平均验证 MDE / P95 (m) | 十种子 |',
        '| --- | --- | ---: | --- |',
    ]
    pilot = {r['candidate']:r for r in csv_rows(root/'pilot_summary.csv')}
    for method,name in decision['selected'].items():
        r = pilot[name]
        lines.append(f"| {method} | {name} | {float(r['macro_MDE']):.3f} / {float(r['macro_P95']):.3f} | "
                     f"{'完成' if method in methods else '留在验证阶段'} |")
    lines.extend(['',
                  '每个方法族按两种条件等权的验证 MDE 选择，P95 用于打破并列。'
                  '四个对照全部扩展。自适应方案若平均 MDE 改善且至少两个配对种子优于 U2，同时平均 P95 增加 ≤0.03 m，进入十种子。','',
                  '## 十种子正式结果','',
                  '| 条件 | 方法 | MDE ± SD (m) | P95 ± SD (m) | TW | CT | KS | RD | 镜像 | AP 覆盖 | ≥2 AP 记录 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for state in states:
        for m in methods:
            r,c = summary[state,m],cover[state,m]
            vals = [f"{float(r[f'{k}_mean']):.3f} ± {float(r[f'{k}_sd']):.3f}" for k in ('MDE','P95')]
            vals += [f"{float(r[f'{k}_mean']):.3f}" for k in ('TW','CT','KS','RD')]
            vals += [f"{r['mirrors']}/{r['seeds']}",f"{float(c['ap_coverage']):.1%}",f"{float(c['ge2']):.1%}"]
            lines.append('| '+' | '.join([ZH[state],m,*vals])+' |')
    lines.extend(['','镜像沿用 S6-C 的全局手性判定。SD 为十个种子的样本标准差，结构指标的 SD 另存 CSV。','',
                  '## 自适应方法的配对收益','',
                  f"实际改进的预设标准为 MDE 同时降低至少 {cfg['practical_gain_m']:.2f} m 和 {cfg['practical_relative_gain']:.0%}，"
                  f"P95 增加至多 {cfg['p95_tolerance_m']:.2f} m，并且至少 {cfg['minimum_final_wins']}/10 个种子的 MDE 降低。"
                  '以下差值为候选减对照，负值表示改善。','',
                  '| 条件 | 自适应方法 | 对照 | ΔMDE (m) | ΔP95 (m) | MDE 改善种子 | 达标 |',
                  '| --- | --- | --- | ---: | ---: | ---: | --- |'])
    interesting = [r for r in pair if r['method'].startswith('Adaptive') and r['reference'] in ('Top50','Uniform')]
    for r in interesting:
        lines.append(f"| {ZH[r['state']]} | {r['method']} | {r['reference']} | {float(r['delta_MDE']):+.3f} | "
                     f"{float(r['delta_P95']):+.3f} | {r['paired_MDE_wins']}/10 | "
                     f"{'是' if r['practical_gain']=='True' else '否'} |")
    for m in (m for m in methods if m.startswith('Adaptive')):
        subset = [r for r in interesting if r['method']==m]
        count = sum(r['practical_gain']=='True' for r in subset)
        lines.extend(['',f"**{m}** 达到实际收益标准的场景与对照组合为 {count}/{len(subset)}。"])
    lines.extend(['','## 空间覆盖','',
                  f"在至少 {cfg['region_min_records']} 条测试记录的 {cfg['region_m']} m 网格中，统计每格至少有两个准确 AP 的记录比例。"
                  '准确指被选中且水平投影角绝对误差 ≤10°。下表统计比例至少为 20% 的区域。','',
                  '| 条件 | 方法 | ≥2 准确 AP 记录 | 达到参考覆盖的区域 |',
                  '| --- | --- | ---: | ---: |'])
    for state in states:
        for m in methods:
            v = [c for c in cells if c['state']==state and c['method']==m and int(c['records'])>=cfg['region_min_records']]
            good = sum(float(c['accurate_ge2'])>=.20 for c in v)
            lines.append(f"| {ZH[state]} | {m} | {float(cover[state,m]['accurate_ge2']):.1%} | {good}/{len(v)} |")
    lines.extend(['',
                  '[验证候选](pilot_summary.csv) · [最终阈值选择](selection.json) · [全部候选参数](candidate_parameters.json) · '
                  '[逐种子测试](per_seed_metrics.csv) · [汇总](summary.csv) · [配对差值](paired_summary.csv) · '
                  '[分 AP 及噪声档覆盖](coverage_by_ap_and_noise.csv) · [S7-B1 同档背景对照](homogeneous_s7b1_reference.csv)', '',
                  '[定位与覆盖](position_and_coverage.png) · [空间覆盖](spatial_coverage.png) · '
                  '[混合 SNR 图谱](charts_mixed_packet.png) · [AP 独立噪声图谱](charts_independent_ap.png)', ''])
    (root/'S7B2_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('S7-B2 report and four figures saved',flush=True)


if __name__=='__main__':
    main()
