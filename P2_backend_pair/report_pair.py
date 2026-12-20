"""Summarize and package the three completed backend pairs."""

import hashlib
from pathlib import Path
import re
import zipfile

from compare_pair import csv_read, json_read, SEEDS


def main():
    data=Path('run01')
    v=json_read(data/'pair_verification.json')
    rows=csv_read(data/'pair_scores.csv')
    by={(int(r['seed']),r['backend']):r for r in rows}
    trace=v['historical_seed10_trace']
    changed=[s for s in SEEDS if by[s,'legacy']['handedness_test']!=by[s,'packed']['handedness_test']]
    both=[s for s in SEEDS if by[s,'legacy']['handedness_test']==by[s,'packed']['handedness_test']=='反']
    lines=['# P2 控制变量实验第二阶段','',
           f'历史原版 seed 10 已复跑。与历史已经保存的测试坐标最大绝对差为 **{trace["historical_prediction_max_abs_delta_m"]:.3g} m**，'
           f'100 轮总损失最大绝对差为 **{trace["historical_loss_max_abs_delta"]:.3g}**。'
           '该复跑同时用作 seed 10 配对的原版结果。','',
           '## 三个种子的未对齐结果','',
           '| Seed | 原版 MDE / P95（m） | 批量 MDE / P95（m） | 原版手性（训练／测试） | 批量手性（训练／测试） | ΔMDE（批量−原版，m） |',
           '| ---: | ---: | ---: | --- | --- | ---: |']
    for s in SEEDS:
        a,b=by[s,'legacy'],by[s,'packed']
        lines.append(f'| {s} | {float(a["MDE_m"]):.3f} / {float(a["P95_m"]):.3f} | {float(b["MDE_m"]):.3f} / {float(b["P95_m"]):.3f} | '
                     f'{a["handedness_train"]}／{a["handedness_test"]} | {b["handedness_train"]}／{b["handedness_test"]} | '
                     f'{float(b["MDE_m"])-float(a["MDE_m"]):+.3f} |')
    lines.extend(['','以中心化预测坐标与真值的二维互协方差行列式符号判定手性。反手性标记整体镜像。'
                  '误差直接由第 100 轮模型的二维输出计算。三组测试结果在参数锁定后评价。',''])
    if both:
        text='、'.join(map(str,both))
        lines.append(f'**Seed {text} 在两个后端均出现镜像。** 这些配对表明镜像在原版训练中也可以出现。')
    if changed:
        lines.append(f'换后端后手性改变的种子为 **{"、".join(map(str,changed))}**。该配对说明相同初值和采样可以得到不同手性的图谱。')
    else:
        lines.append('三个种子的手性判定均随 seed 保持一致。当前结果支持在这三组中保留原版也会出现的解差异。')
    lines.extend(['三组配对无法估计其余种子下的镜像率，也无法分辨优化过程中各浮点算子的作用。','',
                  '## 损失变化','',
                  '| Seed | 后端 | 轮 1 | 轮 25 | 轮 50 | 轮 75 | 轮 100 | 末轮 Lt / Lbi / Lbox |',
                  '| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |'])
    loss=csv_read(data/'loss_curves.csv')
    for r in rows:
        s,b=int(r['seed']),r['backend']
        last=next(x for x in loss if x['seed']==str(s) and x['backend']==b and x['epoch']=='100')
        vals=' | '.join(f'{float(r[f"loss_epoch_{e}"]):.5f}' for e in (1,25,50,75,100))
        terms=' / '.join(f'{float(last[k]):.5f}' for k in ('triplet','bilateration','box'))
        lines.append(f'| {s} | {"原版" if b=="legacy" else "批量"} | {vals} | {terms} |')
    lines.extend(['','总损失取每轮各批的均值。原版在历史入口上加了只记录三元组、损失和参数变化的钩子，保留历史源码和优化调用。'
                  '批量版复用已存的 P2 权重、训练日志与预测。三个批量结果均重新用权重推理，预测逐值匹配存档。','',
                  '[逐种子原始指标](run01/pair_scores.csv) · [完整损失表](run01/loss_curves.csv) · [训练曲线](run01/paired_losses.png) · [未对齐图谱](run01/paired_raw_charts.png)','',
                  '## 配对核验','',
                  '- 两端使用同一 stride5 的 13,345 条训练和 3,336 条测试记录及顺序，固定 λt/λb/λbox=1/1/1、Tc=5 s、'
                  'Tf=∞、Mt=Mb=0.5 m、Mp=3 dB、Pthr=15 dB、最强 AP 框、100 anchors／批、134 步／轮、100 轮以及 Adam 和原学习率计划。',
                  '- 每个 seed 的实际原版初始化参数 SHA-256 与使用原 S5-B 代码重建的初始参数相同。'
                  '原版实录的 100 轮三元组序列，与当前按原批量后端代码确定性重放的序列逐轮匹配。13,400 批的去重记录、有效 AP 对、框数量也一致。',
                  '- 已存批量运行仅记录首轮采样摘要。重放同时核对了这一摘要、运行末尾 NumPy 随机流产生的参考索引、首批分项损失和总梯度范数。'
                  '批量日志未存首步 Adam 参数增量。逐轮对照的批量侧来自重放。',
                  '',
                  '[控制变量核验](run01/pair_verification.json) · [300 个逐轮三元组摘要](run01/epoch_triplets.csv) · [六份原始预测](run01/raw_test_charts.npz)',
                  '',
                  '实验止于 seed 10、11、12 的三组配对。D2 和 D6 的结果继续使用原存档。'])
    report=Path('P2_BACKEND_PAIR_REPORT.md')
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for path in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        assert Path(path).is_file()
    assert len(rows)==6 and len(loss)==600 and len(csv_read(data/'epoch_triplets.csv'))==300
    files=[report,*sorted(Path('.').glob('*.py')),*sorted(p for p in data.rglob('*') if p.is_file())]
    path=Path('P2_BACKEND_PAIR.zip')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            z.write(p,'P2_backend_pair'/p)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
    print('Archive',len(files),path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main()
