"""Write the Chinese S5-B report from completed model and evaluation artifacts."""

import csv
from pathlib import Path

import numpy as np

from train_s5b import Treatment, read_json, write_csv


def rows(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ('',None) else np.nan


def show(x,precision=3):
    return f'{num(x):.{precision}f}' if np.isfinite(num(x)) else '—'


def mean_sd(row,key,p=3,scale=1.,suffix=''):
    mean,sd=num(row[f'{key}_mean'])*scale,num(row[f'{key}_sd'])*scale
    if not np.isfinite(mean):
        return '—'
    return f'{mean:.{p}f} ± {sd:.{p}f}{suffix}' if np.isfinite(sd) else f'{mean:.{p}f}{suffix}'


def table(lines,columns,values):
    lines.extend(['','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |'])
    lines.extend('| '+' | '.join(map(str, row))+' |' for row in values)
    lines.append('')


def delta(pairs,reference,test,metric):
    v=pairs[(reference,test,metric)]
    return num(v['mean_test_minus_reference']),num(v['sd_test_minus_reference']),int(v['lower_count'])


def orientation_diagnostic(root,plan):
    results=[]
    for name,setting in plan['methods'].items():
        if name=='B1':
            continue
        treatment=Treatment(**setting)
        for seed in plan['formal_seeds']:
            folder=root/'formal'/treatment.key()/f'seed{seed}'
            file=folder/('test_b2.npz' if name=='B2' else 'test_base.npz')
            with np.load(file,allow_pickle=False) as d:
                x=d['predicted_xy'].astype(np.float64)
                y=d['true_xy'].astype(np.float64)
            handedness='unavailable'
            angle=None
            if np.isfinite(x).all():
                covariance=(x-x.mean(axis=0)).T@(y-y.mean(axis=0))
                det=float(np.linalg.det(covariance))
                handedness='reflected' if det<0 else ('same' if det>0 else 'indeterminate')
                if handedness=='same':
                    angle=float(np.degrees(np.arctan2(covariance[0,1]-covariance[1,0],np.trace(covariance))))
            results.append(dict(method=name,seed=seed,orientation=handedness,proper_rotation_deg=angle))
    write_csv(root/'orientation_diagnostic.csv',results)
    return results


def main():
    cfg=read_json('config.json')
    root=Path(cfg['output_dir'])
    meta=read_json(root/'alignment_s5b.json')
    verify=read_json(root/'packed_smoke/passed.json') if (root/'packed_smoke/passed.json').exists() else {}
    formal=read_json(root/'formal_complete.json')
    evaluation=read_json(root/'evaluation_complete.json')
    plan=read_json(root/'selected_plan.json')
    by={r['method']:r for r in rows(root/'summary_scores.csv')}
    pairs={(r['reference'],r['test'],r['metric']):r for r in rows(root/'paired_differences.csv')}
    quality={(r['split'],r['quality'],r['axis']):r for r in rows(root/'quality_coverage.csv')}
    scan=rows(root/'validation_scan.csv')
    orientation=orientation_diagnostic(root,plan)
    best=plan['best_direction_val_xy']
    displacement,sd,wins=delta(pairs,'P2','D6','MDE')
    csi_displacement,csi_sd,csi_wins=delta(pairs,'P2','D6_CSI','MDE')
    tendency='降低' if displacement<0 else '升高' if displacement>0 else '保持'
    lines=[
        '# S5-B　方向几何损失与信道图谱联合训练',
        '',
        f'在原 {meta["counts"][2]:,} 条 stride5 测试记录上，P2 的十种子 MDE 为 **{mean_sd(by["P2"],"MDE")} m**，'
        f'使用验证集真实坐标选权重的 D6 为 **{mean_sd(by["D6"],"MDE")} m**。'
        f'同种子比较使 MDE 平均{tendency} **{abs(displacement):.3f} m**，'
        f'配对差标准差 **{sd:.3f} m**，{wins}/10 个种子下降。'
        f'完全按照 CSI 指标选权重的 D6_CSI 为 **{mean_sd(by["D6_CSI"],"MDE")} m**，'
        f'与 P2 的配对差为 **{csi_displacement:+.3f} ± {csi_sd:.3f} m**，{csi_wins}/10 个种子下降。',
        '',
        f'验证集预先选定的最佳方向方法是 **{best}**。共完成 **{formal["unique_models"]} 次独立模型训练**和'
        f' **{evaluation["per_seed_rows"]} 条方法／种子测试评价**。共享超参数及权重的标签复用同一模型。',
        '',
        '## 1　数据、模型与监督信息',
        '',
        '- 直接复用 S5-A 的 16,681 条原 stride5 记录的顺序与 E2 方向观测。逐值核对时间戳、记录键、S5-A 真值参考变换和原 P2 测试索引的原顺序。'
        '网格中的原始坐标系与原复现模型坐标系之间使用已知预处理旋转。仅把 AP 几何移入训练框架，并在越界诊断时引用场地坐标。'
        '报告的直接定位误差始终用原坐标框架中模型原始输出与真值比较。',
        '- 扫参使用 S3 的 10,676 条训练和 2,669 条验证记录。预先锁定权重和消融组后，'
        '每个方法均在原 13,345 条训练记录上重训并评估原 3,336 条测试记录。正式种子为 10–19，固定数据划分种子 10。'
        '验证扫描与正式重训分别为每轮 107 和 134 步，各阶段内统一步数，正式训练与旧工程一致。',
        '- 沿用 32 通道 × 13 taps 的复数输入，以及旧工程的 416 维归一化幅度特征。'
        'FCNet 隐层 416／208／104／52／26，输出 2 维，Adam 初始学习率 0.001，StepLR 每 25 轮乘 0.1。'
        '100 个 anchor 为一批，训练 100 轮，Tc=5 s、Tf=∞、margin=0.5，每 anchor 一组原采样三元组。',
        '- P2 沿用历史复现的 `L_triplet + L_bilat + L_box`，两项 AP 几何权重均为 1，自第 1 轮使用三元组。'
        '原边条件为 AP 功率大于 15 dB，功率差大于 3 dB，双边定位 margin 为 0.5，LoS 包围盒取原 AP 策略。',
        '- B1 对原样输出计算局部结构指标。B2 使用与 B1 相同的训练权重，'
        '依原协议从原训练集选择 10 个带真实位置的参考样本拟合仿射映射。'
        'P2 和全部 D、Q 方法的直接定位评价由模型原始输出完成，训练监督来自时间、AP 部署和 CSI。',
        '- 初次 B2 评价发现缓存多了一列仿射计算用的齐次坐标。修正保存逻辑后，重新核对十个种子的二维预测并完成评价，'
        '保留原参考索引、仿射矩阵和模型权重。 [B2 维度回归测试](test_alignment.py)',
        '- S5-A 已在同一原测试集上探索过几何约束，因此本阶段延续的是固定划分下的同场景对照。'
        '本轮的损失权重及质量方法使用预设或验证结果锁定。',
        '',
        '[样本和划分](run01/split_indices.npz) · [对齐核查](run01/alignment_s5b.json) · [配置](config.json) · [原代码快照](legacy/main.py)',
        '',
        '## 2　方向损失、实现检查与权重选择',
        '',
        '固定 UE 高度 0.94 m。方向余弦以平方残差求每轴加权均值。相位以 $1-\\cos(\\phi^{pred}-\\phi^{CSI})$ 计算，'
        '使用 S5-A 同一组 128 频点的等效圆周聚合。每轴权重单独归一化，空轴损失为零。'
        '方向项作用于每批实际转发的去重 CSI 记录，AP 方位、标称高度和方向观测作为损失输入。'
        '正式主结果采用二值筛选。D3、D5 的水平和垂直掩码分别生效。',
        '水平阈值沿用平均 R_sub≥0.90、R_pair≥0.80、AP 中位 SNR≥10，'
        '垂直阈值为平均 R_sub≥0.90、R_pair≥0.90、垂直对端点较低 SNR 的中位数≥10。',
        '',
        '| 组 | 基础 | 新增方向约束 |',
        '| --- | --- | --- |',
        '| D1 | B1 | 全 AP 水平方向余弦 |',
        '| D2 | B1 | 筛选后水平方向余弦 |',
        '| D3 | B1 | 独立筛选的水平、垂直方向余弦 |',
        '| D4 | B1 | 筛选后水平圆周相位 |',
        '| D5 | B1 | 独立筛选的水平、垂直圆周相位 |',
        '| D6 | P2 | 验证集选择全 AP 或筛选后的水平圆周相位 |',
        '',
        '扫描先对水平权重比较 0.01、0.1、0.5、1、2、5、10，再固定各协议选出的水平权重比较 β=0.1、0.5、1、2。'
        'D6 在全 AP 水平相位 Q0 与筛选后水平相位 Q1 中选择。测试预测仅在写出固定参数清单后运行。',
        '',
        '- **验证集坐标协议**按验证集直接 XY MDE 最小选择。D1–D6 和以 D2 为固定基准的 Q0–Q5 使用了验证位置进行模型选择。'
        '这些方法的参数更新仍然没有真实 UE 坐标标签。',
        '- **CSI 协议**使用固定验证时间三元组损失，加上至少两个合格水平 AP 样本上的圆周相位损失。'
        '两个值各除以同基础模型 B1 或 P2 的验证值，再相加。D1_CSI–D6_CSI 对该分数独立选择。'
        '两个子分数及坐标验证指标保存在同一扫描表中，CSI 协议的排序仅使用前两项。',
        '  D3_CSI、D5_CSI 沿用 S4 的冻结垂直门限。该门限在 S4 曾按验证集几何角精度选择，'
        '因此这两组的 CSI 协议指 S5-B 权重选择不读取坐标。',
    ]
    if verify:
        peak=max(v['initial_max_abs_difference'] for v in verify.values())
        lines.extend(['',f'为加速同配置的多种子重复，正式和扫参使用批量执行互相独立的 FCNet 与 Adam 状态。'
                         f'核查了原采样顺序、B2 参考索引以及 B1 和 P2+双轴的前三轮轨迹，首批损失和梯度范数的最大绝对差为 {peak:.2g}。'
                         f'批量 GPU 运算会有浮点舍入差异。本轮比较使用同一后端。 [调度对照](run01/packed_smoke/passed.json)'])
    table(lines,['方法','坐标协议 λh／λv','坐标协议质量','CSI 协议 λh／λv','CSI 协议质量'],
          [[f'D{i}',
            f'{plan["methods"][f"D{i}"]["lambda_h"]:g} / {plan["methods"][f"D{i}"]["lambda_v"]:g}',
            plan['methods'][f'D{i}']['quality'],
            f'{plan["methods"][f"D{i}_CSI"]["lambda_h"]:g} / {plan["methods"][f"D{i}_CSI"]["lambda_v"]:g}',
            plan['methods'][f'D{i}_CSI']['quality']] for i in range(1,7)])
    calibrated=[]
    for i in range(1,7):
        name=f'D{i}'
        setting=Treatment(**plan['methods'][name])
        log=rows(root/f'validation_runs_{plan["training_backend"]}'/setting.key()/'gradients.csv')[:3]
        h=np.array([num(r['grad_h'])*setting.lambda_h for r in log])
        v=np.array([num(r['grad_v'])*setting.lambda_v for r in log])
        trip=np.array([num(r['grad_triplet']) for r in log])
        raw_h=np.array([num(r['h']) for r in log])
        raw_v=np.array([num(r['v']) for r in log])
        raw_trip=np.array([num(r['triplet']) for r in log])
        calibrated.append([name,*[f'{a.min():.3g}–{a.max():.3g}' for a in (raw_trip,raw_h,raw_v)],
                           *[f'{np.median(a/np.maximum(trip,1e-12)):.3g}' for a in (h,v)]])
    table(lines,['组','初始三元组损失范围','初始水平损失范围','初始垂直损失范围','λh·梯度／三元组梯度','λv·梯度／三元组梯度'],
          calibrated)
    lines.extend(['初始范围来自固定扫描种子的前三个 batch，梯度比取这些 batch 的中位数。'
                  '梯度为整个网络参数的 L2 范数。P2 另有双边定位和盒损失，完整逐项梯度在各训练目录。',
                  '',
                  f'完成 {len(scan)} 条配置登记，重复设置只训练一次。',
                  '[验证扫参 CSV](run01/validation_scan.csv) · [锁定参数](run01/selected_plan.json) · '
                  '[水平扫参](run01/figures/horizontal_weight_scan.png) · [垂直扫参](run01/figures/vertical_weight_scan.png)',
                  '',
                  '## 3　原测试集正式结果',
                  '',
                  '所有显示的误差和局部指标按种子先独立计算，再报告十种子的均值 ± 样本标准差。'
                  'TW、CT、KS 和 RD 复用原函数，TW/CT 取测试记录数的 5% 作为邻居数。KNN@10 是真值与预测的 10 邻居重合比例。'])
    labels=['B1','B2','P2',*[f'D{i}' for i in range(1,7)],*[f'D{i}_CSI' for i in range(1,7)]]
    table(lines,['方法','MDE m','RMSE m','中位 m','P95 m','<0.5 m','<1 m','<2 m'],
          [[k,*[mean_sd(by[k],m,3 if not m.startswith('lt') else 1,1 if not m.startswith('lt') else 100,
                        '' if not m.startswith('lt') else '%') for m in ('MDE','RMSE','median_m','P95','lt_0p5m','lt_1m','lt_2m')]] for k in labels])
    table(lines,['方法','TW','CT','KS','RD','KNN@10','坍塌次数／10','越界率'],
          [[k,*[mean_sd(by[k],m,4) for m in ('TW','CT','KS','RD','KNN10')],by[k]['collapse_count'],
            mean_sd(by[k],'out_of_bounds_ratio',2,100,'%')] for k in labels])
    lines.extend(['坍塌判定为出现非有限输出、二维短长轴离散尺度比低于 0.01，或米制坐标的长轴标准差低于 0.25 m。'
                  '越界按同一个 S5-A 场景矩形诊断。非有限比例、训练失败计数、方向指标分别随种子保存。',
                  '',
                  '[测试汇总](run01/summary_scores.csv) · [各随机种子](run01/per_seed_scores.csv) · '
                  '[定位 CDF](run01/figures/test_position_cdf.png) · [同种子配对差](run01/paired_differences.csv)',
                  '',
                  '### 镜像与方向诊断',
                  '',
                  '从测试输出与真值的中心化二维互协方差行列式判定整体镜像。'
                  '对正手性结果再用互协方差的对称、反对称分量测量整体角偏移。'
                  '这些数值仅用于离线方向诊断，计算时没有生成对齐后的预测坐标。',
                  ' [逐种子方向诊断](run01/orientation_diagnostic.csv)'])
    table(lines,['方法','反手性种子','正手性种子的绝对角偏移中位 °'],
          [[k,sum(r['orientation']=='reflected' for r in orientation if r['method']==k),
            show(np.median([abs(r['proper_rotation_deg']) for r in orientation
                            if r['method']==k and r['proper_rotation_deg'] is not None]),2)
            if any(r['proper_rotation_deg'] is not None for r in orientation if r['method']==k) else '—']
           for k in ['B2','P2',*[f'D{i}' for i in range(1,7)],'D6_CSI']])
    legacy_meta=Path(cfg['legacy_dir'])/'results/p1p2-stride5-20261209-172746-GVwjcV/p2/verified_metrics.json'
    if legacy_meta.exists():
        prior=read_json(legacy_meta)['metrics']['mean_m']
        current=next(r for r in rows(root/'per_seed_scores.csv') if r['method']=='P2' and r['seed']=='10')
        lines.append(f'历史单种子 P2 的 MDE 为 {prior:.3f} m。本轮同样的 seed 10 为 {num(current["MDE"]):.3f} m。'
                     f'正式对比使用全部十个种子的结果。')
    lines.extend([
                  '',
                  '## 4　方向、筛选和双轴消融'])
    tw=delta(pairs,'B1','D1','TW')
    ct=delta(pairs,'B1','D1','CT')
    lines.extend(['',f'B1 到 D1 的 TW 平均配对差为 {tw[0]:+.4f}，CT 为 {ct[0]:+.4f}。'
                   f'D1 的原始米制输出 MDE 为 {mean_sd(by["D1"],"MDE")} m。'
                   'B1 的图谱使用任意坐标系，B1 与 D1 的配对比较以局部结构为准。'])
    table(lines,['配对','MDE 后者−前者 m','P95 后者−前者 m','MDE 下降种子数'],
          [[f'{a} → {b}',f'{delta(pairs,a,b,"MDE")[0]:+.3f} ± {delta(pairs,a,b,"MDE")[1]:.3f}',
            f'{delta(pairs,a,b,"P95")[0]:+.3f} ± {delta(pairs,a,b,"P95")[1]:.3f}',f'{delta(pairs,a,b,"MDE")[2]}/10']
           for a,b in [('D1','D2'),('D2','D3'),('D2','D4'),('D4','D5'),('P2','D6'),('P2','D6_CSI'),('B2',best)]])
    table(lines,['方法','合格水平 CSI 余弦 MAE','合格垂直 CSI 余弦 MAE','合格水平 CSI 相位 MAE °','合格垂直 CSI 相位 MAE °'],
          [[k,*[mean_sd(by[k],m) for m in ('csi_cos_mae_h','csi_cos_mae_v','csi_phase_mae_deg_h','csi_phase_mae_deg_v')]]
           for k in ['P2','B2',*[f'D{i}' for i in range(1,7)],'D6_CSI']])
    lines.extend(['逐记录诊断同时保存相对 CSI 和真实几何参考的误差，真实几何参考由 UE 真值 XY 和同一标称高度构造。'
                  '合格方向观测使用同一固定水平、垂直门限。 [按有效 AP 数分组](run01/ap_count_summary.csv) · '
                  '[AP 数量分组图](run01/figures/qualified_ap_counts.png)',
                  '',
                  '### 连续加权',
                  '',
                  '六种 Q 权重均固定 D2 在验证集选择的水平余弦权重，并以同一 10 种子运行。'
                  'Q5 使用三个 sigmoid 权重的乘积，中心为 R_sub=0.90、R_pair=0.80、SNR=10 dB，'
                  '尺度分别为 0.05、0.08、5 dB，转换后权重范围在 0 和 1 之间。'
                  '最终各轴以批权重总量归一，另报告 Kish 有效观测数和正权重覆盖。'])
    table(lines,['质量组','MDE m','P95 m','训练水平权重总量','训练水平 AP 正权重覆盖','训练有效观测量'],
          [[k,mean_sd(by[k],'MDE'),mean_sd(by[k],'P95'),show(quality['original_train',k,'H']['sum_weights'],1),
            f'{100*num(quality["original_train",k,"H"]["ap_coverage"]):.2f}%',
            show(quality['original_train',k,'H']['effective_observations'],0)] for k in [f'Q{i}' for i in range(6)]])
    q_change,q_sd,q_wins=delta(pairs,'Q1','Q5','MDE')
    lines.extend([f'在固定方向损失权重时，Q5 相对二值 Q1 的同种子 MDE 差为 **{q_change:+.3f} ± {q_sd:.3f} m**，'
                  f'有 **{q_wins}/10** 个种子下降。这个差值衡量本实验中的连续加权收益。',''])
    lines.extend(['上述配对差按同种子计算，均值差和胜出次数用来描述本次重复实验的大小与稳定性。'
                  '不同有效 AP 数和采集位置的结果属于当前部署下的实验观察。'
                  '双轴和连续权重的复杂度是否划算，以配对误差和局部结构表共同判断。',
                  '',
                  '[质量权重统计](run01/quality_coverage.csv) · [质量消融图](run01/figures/quality_ablation.png)',
                  '',
                  '## 5　可视化与复现',
                  '',
                  '[真实运动轨迹](run01/figures/ground_truth_trajectory.png) · '
                  '[基线与方向信道图谱](run01/figures/test_charts_seed10.png) · '
                  '[未对齐 XY 轨迹叠图](run01/figures/raw_coordinates_overlay.png) · '
                  '[误差空间分布](run01/figures/spatial_position_error.png) · '
                  '[总损失、三元组和方向损失](run01/figures/training_loss_curves.png) · '
                  '[D6 十种子图谱](run01/figures/seed_comparison_D6.png)',
                  '',
                  '每个正式模型目录 `run01/formal/<配置>/seed<种子>` 包含 PyTorch 权重、训练损失 CSV、'
                  '抽查梯度 CSV、测试坐标与逐样本误差、文件号／时间戳／记录索引以及状态。'
                  '[方法与目录映射](run01/selected_plan.json) 可追溯重用配置。'
                  '对所有确认方法，报告保留坐标选择和 CSI 选择各自使用的信息来源。',
                  '',
                  '```bash',
                  'python -B -m unittest -v test_direction',
                  'bash run_suite.sh',
                  '```',
                  '',
                  '[方向损失](direction.py) · [单元测试](test_direction.py) · [训练入口](run_s5b.py) · '
                  '[GPU 批处理](packed_training.py) · [正式评价](evaluate_s5b.py) · [原流程训练对照](train_s5b.py)',
                  ''])
    Path('S5B_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()
