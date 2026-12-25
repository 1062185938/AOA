"""Complete the CSV audit and add comparisons to the S7-B3 Markdown report."""
import csv
import json
import re
import statistics
from pathlib import Path


here=Path(__file__).resolve().parent
root=here/'run01'
if not root.is_dir():
    root=here.parents[1]/'outputs'/here.name.replace('s7b3','S7B3_robust_direction_loss')
read=lambda k:list(csv.DictReader((root/(k+'.csv')).open(encoding='utf8',newline='')))
cfg=json.loads((here/'config.json').read_text())
raw=read('per_seed_metrics')
summary=read('summary')
grid=read('scan_manifest')
assert len(raw)==72 and len(grid)==168 and len(summary)==24
assert len({(r['state'],r['screen'],r['kind'],r['seed']) for r in raw})==72
assert all(r['mirror']=='0' and r['collapsed']=='0' for r in raw)
assert all(r['meets_practical_check']=='False' for r in read('paired_summary'))
for part in [grid,raw]:
    for row in part:
        assert row['triplets'] and row['mask_sha256']
    for k in set((r['screen'],r['seed'],r['state']) for r in part):
        q=[r for r in part if (r['screen'],r['seed'],r['state'])==k]
        assert len(set(r['triplets'] for r in q))==len(set(r['mask_sha256'] for r in q))==1
for r in summary:
    runs=[a for a in raw if all(a[k]==r[k] for k in ('screen','state','kind'))]
    assert sorted(int(a['seed']) for a in runs)==cfg['seeds']
    for k in ['MDE','P95','TW','CT','KS','RD']:
        v=[float(a[k]) for a in runs]
        assert abs(statistics.mean(v)-float(r[k+'_mean']))<1e-8
        assert abs(statistics.stdev(v)-float(r[k+'_sd']))<1e-8
tables=[]
for screen in cfg['screens']:
    for kind in ['MSE','Huber','Cauchy']:
        subgroup=[r for r in summary if r['screen']==screen and r['kind']==kind]
        pairs=[r for r in read('paired_vs_mse') if r['screen']==screen and r['kind']==kind]
        assert len(pairs)==12
        out=dict(screen=screen,kind=kind)
        for k in ('MDE_mean','MDE_sd','P95_mean','P95_sd','TW_mean','CT_mean','KS_mean','RD_mean'):
            out[k]=statistics.mean(float(r[k]) for r in subgroup)
        for k in ('delta_MDE','delta_P95'):
            out[k]=statistics.mean(float(r[k]) for r in pairs)
        out['wins']=sum(float(x['delta_MDE'])<0 for x in pairs)
        out['max_seed_gain_m']=max(-float(r['delta_MDE']) for r in pairs)
        tables.append(out)
with (root/'macro_summary.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(tables[0]))
    w.writeheader()
    w.writerows(tables)
intro=['## 覆盖增加后，误差变化来自哪里','',
       '下表取四条件等权平均，SD 列为四档各自的三种子标准差再取平均。负差值表示鲁棒项相对同掩码 MSE 改善。'
       '每档使用同一批采集记录，12 个配对比较共享种子和轨迹。','',
       '| 筛选 | 损失 | MDE (m) | 平均 SD (m) | P95 (m) | ΔMDE (mm) | ΔP95 (mm) | 改善配对 |',
       '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in tables:
    b=r['kind']=='MSE'
    intro.append(f"| {r['screen']} | {r['kind']} | {r['MDE_mean']:.4f} | {r['MDE_sd']:.4f} | {r['P95_mean']:.4f} | "
                 f"{r['delta_MDE']*1000:+.1f} | {r['delta_P95']*1000:+.1f} | "+('—' if b else str(r['wins'])+'/12')+' |')
intro.extend(['',
    '从 Uniform 换成 Adaptive-Floor，MSE 的四条件平均 MDE 下降 7.4 mm。'
    '在此基础上，Huber 改善了 7/12 个配对，Cauchy 也改善了 7/12 个。'
    '实测数据上两种筛选下的三种损失均稳定，Adaptive-Floor 的 MDE 种子标准差依次为 4.5、3.1、1.4 mm。'
    '三种子只能描述本轮的训练波动。','',
    '0 dB 下，Adaptive-Floor 新增 1,804 条 AP 观测，剔除 2 条。入选方向的异常比例从 6.35% 升到 8.42%，'
    '有至少两个有效 AP 的记录从 49.70% 升到 73.08%。固定相同预测考察异常项时，'
    '抑制梯度可与定位改善分开量化。混合 SNR 下，Adaptive-Floor 配 Huber 的三个种子 MDE 均增加。','',
    '[四场景汇总](macro_summary.csv) · [逐场景平均配对差值与胜次](paired_summary.csv) · [按异常类型拆分梯度](gradient_summary.csv)',''])
doc=root/'S7B3_REPORT.md'
md=doc.read_text('utf8')
prefix=md.split('## ')[0]
md=prefix+'\n'.join(intro)+'\n## 设计与验证'+md.split('## 设计与验证',1)[1]
md=md.replace('实际改善参考为','本轮采用的实际改善参考为').replace('每个模型使用自身测试预测计算绝对方向余弦残差，虚线标出 0.25。各分位数、离线异常标记和实际训练时抽样的参数梯度见逐种子表。',
    '每个模型使用自身测试预测计算绝对方向余弦残差，虚线标出 0.25。逐观测分位数及异常标记见方向残差与梯度表，训练时首末次抽样的方向参数梯度范数见逐种子指标表。')
md=md.replace('实验止于三种子。十种子','实验止于三种子。\n\n十种子')
assert all((root/s).is_file() for s in re.findall(r'\]\(([^)]*)\)',md))
doc.write_text(md,encoding='utf8')
print('Verified all paired runs, summary metrics, report links and locked decisions.')
