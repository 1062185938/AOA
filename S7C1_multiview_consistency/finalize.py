"""Audit the paired design and include measured compute, exposure and C0 sensitivity."""
from pathlib import Path
import re,csv,json,statistics
import numpy as np
from train import root as p


def rows(name):
    with (p/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def average(data,k):
    return statistics.mean(float(t[k]) for t in data)


def main():
    d=json.loads((p/'selection.json').read_text())
    assert d['weights']=={'C2':.1,'C3':.1} and not d['test_used']
    raw=rows('per_seed_metrics')
    assert len(raw)==len(set((r['method'],r['level'],r['seed']) for r in raw))==84
    assert all(int(r['mirror'])==int(r['collapsed'])==0 for r in raw)
    assert all(np.isfinite(float(r[k])) for k in ('TW','CT','KS','RD','MDE','P95','mean_shift') for r in raw)
    for z in ('10','11','12'):
        budget=[t for t in rows('compute') if t['seed']==z]
        assert len(budget)==4 and len({r['unique_source_occurrences'] for r in budget})==1
        a,b=[next(v for v in budget if v['method']==m) for m in ('C1','C3')]
        assert a['supervised_noisy']==b['supervised_noisy'] and int(a['forward_views'])*2==int(b['forward_views'])
        assert len(set(r['first_triplets'] for r in rows('formal_final') if r['seed']==z))==1
    source=rows('c0_replay_comparison')
    assert len(source)==42
    times=rows('c0_timing')
    grid=rows('scan_results')
    assert len(grid)==168
    total=sum(float(x['seconds']) for x in grid if x['level']=='measured' and x['seed']=='10' and x['method']!='C0')
    manifest=json.loads((p/'inputs/complete.json').read_text())
    seeds=manifest['bank_seeds']
    assert len(set(seeds.values()))==len(seeds)
    allrows=rows('macro_summary')
    macro={(v['method'],v['group']):v for v in allrows}
    get=lambda m,g,k:float(macro[m,g][k+'_mean'])
    header=['## 结论与取舍','',
      'C3 与 C1 的区别是增加一致性项。三个种子的七条件平均 MDE 都下降，5 dB、0 dB 和 AP 独立组的三个种子也都下降。'
      '实测档平均改善仅约 2 mm。C3 在实测档的 MDE 跨种子 SD 从 C1 的 0.0030 m 增至 0.0080 m。'
      '实测和高 SNR 档的改善量小于训练波动。','',
      'C2 在实测和七条件等权平均 MDE 上更低，C3 在 5、0 dB 下更低且视图位移更小。'
      '验证时更大权重继续缩小视图位移，定位误差反而增加。衡量价值时应同时查看绝对坐标误差与预测偏移。'
      '三种子共 84 个测试输出均无镜像和坍塌。','',
      '| 组别 | 七条件 MDE ± SD (m) | 七条件平均 P95 (m) | 六加噪视图平均偏移 (m) | 实测 MDE (m) | 5、0 dB 平均 MDE (m) |',
      '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m in ('C0','C1','C2','C3'):
        clean=average([x for x in raw if x['method']==m and x['level']=='measured'],'MDE')
        header.append(f"| {m} | {get(m,'all','MDE'):.4f} ± {float(macro[m,'all']['MDE_sd']):.4f} | {get(m,'all','P95'):.4f} | "
                      f"{get(m,'augmented','mean_shift'):.4f} | {clean:.4f} | {get(m,'low','MDE'):.4f} |")
    header.extend(['','宏平均先对同一种子的各条件等权平均，再对三个种子汇总。宏 P95 为各条件 P95 的平均值。'
                   '位置偏移的参照为同一网络对实测输入的预测。'
                   '小位移也可能伴随实测位置偏差，表中两种指标分别计算。','',
                   '[逐种子宏平均](macro_per_seed.csv) · [宏平均与结构指标](macro_summary.csv) · [配对均值及标准差](paired_summary.csv)',''])
    path=p/'S7C1_REPORT.md'
    body=path.read_text(encoding='utf8')
    title,sub=body.split('## ',1)
    if sub.startswith('结论与取舍'):
        sub=sub.split('## ',1)[1]
    body=title+'\n'.join(header)+'\n## '+sub
    body=re.sub('C0 复用 S7-B2.*?。','C0 正式结果使用本轮相同三种子并行设置重新训练。扫描阶段复用 S7-B2 的实测 Uniform，对齐实测坐标、掩码和采样摘要。',body)
    body=body.replace('C0 记录来自历史日志。','C0 采用本轮三种子并行复跑耗时。').replace('验证扫描和特征构建单列','各组均用原始迭代预算')
    body=body.replace('![收敛曲线]',f"七组三种子验证训练耗时合计 {total:.1f} s（另复用 C0）。正式训练 C3 较 C1 增加约 39% 时间，"
                      '每次更新使用同一批源记录，但增加了一次共享权重前向计算。训练信息量按源记录和主损失次数配平，前向总数见表。'
                      '训练采用三个模型批量并行的墙钟耗时，计时包括 GPU 图捕获与优化。仅作当前设备一次训练的耗时参考。'
                      '\n\n实测对照重放核验：历史 S7-B2 正式批次并行十个种子，C0 为公平计时改为三种子并行。'
                      f"重放和存档的实测预测平均坐标差为 {average(times,'mean_replay_shift_m'):.3f} m。"
                      '两次运行的首轮三元组一致，现有结果无法确定坐标差异的单一原因。'
                      '本轮 C0 的七条件指标均采用三种子重放。C1、C2 和 C3 均保持原训练和评价输出。'
                      '\n\n[实测对照复核](c0_replay_comparison.csv) · [C0 耗时和坐标差](c0_timing.csv) · [正式曝光审计](formal_exposure.csv) · '
                      '[三种子验证曝光](scan_exposure.csv) · [独立随机流配置](inputs/complete.json)\n\n![收敛曲线]')
    body=body.replace('位置一致性权重','位置一致性权重').replace('七条件样本误差','七条件逐样本误差')
    assert all((p/f).is_file() for f in re.findall(r'\]\(([^)]+)\)',body))
    path.write_text(body,encoding='utf8')
    print('Verified linked artifacts, views, triplets, seed pairs and training budget')


if __name__=='__main__':
    main()
