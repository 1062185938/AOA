"""Merge the frozen three-seed archive and the seven new seeds."""
from pathlib import Path

import numpy as np
from scipy.stats import t
from report_s6d import (METRICS,METHODS,STATES,arrays,read,rows,write,init,score,save,plt)

root=Path('run02')
manifest=read(root/'combined_manifest.json')
prior=rows(Path('run01/per_seed_metrics.csv'))
ids=arrays(root/'split_indices.npz')['test']
truth=np.load(Path(read('../S5B_joint_training/config.json')['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
init(ids,truth)
stats=[]
for old in prior:
    base={k:old[k] for k in ('condition','method','path')}
    stats.append(dict(**base,seed=int(old['seed']),source='run01',
                      **{k:float(old[k]) for k in METRICS},orientation=old['orientation']))
for r in manifest['rows']:
    if r['seed']<13:
        continue
    path=Path(r['path'])
    pred=arrays(path/'test_prediction.npz')
    np.testing.assert_array_equal(pred['index'],ids)
    a=score(pred['xy'])
    loss=np.array([[float(v[k]) for k in ('total','triplet','h')] for v in rows(path/'loss.csv')])
    assert loss.shape==(100,3) and np.isfinite(loss).all()
    np.testing.assert_allclose(loss[:,0],loss[:,1]+5*loss[:,2],atol=1e-6,rtol=1e-5)
    stats.append(dict(**r,source='run02',**{k:a[k] for k in METRICS},orientation=a['orientation']))
lookup={(r['condition'],r['method'],r['seed']):r for r in stats}
assert len(stats)==len(lookup)==60
all_seeds=list(range(10,20))
summary,pairs,groups=[],[],[]
for state in STATES:
    for method in METHODS:
        values=[lookup[state,method,s] for s in all_seeds]
        record=dict(condition=state,method=method,seeds=10,mirrored=sum(r['orientation']=='reflected' for r in values))
        for key in METRICS:
            a=np.array([r[key] for r in values])
            record.update({key+'_mean':float(a.mean()),key+'_sd':float(a.std(ddof=1))})
        summary.append(record)
    paired=[dict(condition=state,seed=s,**{f'delta_{m}':lookup[state,'D2-Pair-W',s][m]-lookup[state,'D2-Pair',s][m]
                                          for m in METRICS}) for s in all_seeds]
    pairs.extend(paired)
    for name,subset in [('10–19',paired),('10–12',paired[:3]),('13–19',paired[3:])]:
        for m in ('MDE','P95'):
            d=np.array([p[f'delta_{m}'] for p in subset])
            mean=float(d.mean())
            sd=float(d.std(ddof=1))
            margin=float(t.ppf(.975,len(d)-1)*sd/np.sqrt(len(d)))
            groups.append(dict(condition=state,seeds=name,metric=m,n=len(d),mean_m=mean,sd_m=sd,
                               ci_low_m=mean-margin,ci_high_m=mean+margin,improved=int((d<0).sum())))
write(root/'per_seed_metrics.csv',stats)
write(root/'summary.csv',summary)
write(root/'paired_deltas.csv',pairs)
write(root/'paired_summary.csv',groups)

fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
for i,state in enumerate(STATES):
    data=[p for p in pairs if p['condition']==state]
    for j,m in enumerate(('MDE','P95')):
        ax=axes[i,j]
        delta=np.array([r['delta_'+m] for r in data])
        ax.bar(all_seeds,delta,color=['#94a3b8']*3+['#168674']*7)
        ax.axhline(0,color='#374151',lw=.8)
        ax.set(title=('Measured Local' if i==0 else '10 dB')+f' · {m}',xticks=all_seeds,
               xlabel='Seed',ylabel='Pair-W minus Pair (m)')
save(fig,root/'paired_seed_deltas.png')

text=[
    '# S6D · 固定逐阵元对逆方差加权的十种子扩展','',
    '复用 seed 10–12 的 18 个原结果，补跑 seed 13–19 的 42 个模型。'
    '沿用实测 Local 和同一 10 dB 噪声、U2 掩码、输入特征和训练配置。'
    '固定 β=0.04、γ=1，沿用每个 AP 内六对权重和为 1 的归一化，没有重新扫参。','',
    '| 条件 | 方法 | MDE 均值 ± SD (m) | P95 均值 ± SD (m) |',
    '| --- | --- | ---: | ---: |'
]
for r in summary:
    text.append(f"| {STATES[r['condition']]} | {r['method']} | {r['MDE_mean']:.3f} ± {r['MDE_sd']:.3f} | "
                f"{r['P95_mean']:.3f} ± {r['P95_sd']:.3f} |")
text.extend(['','## Pair-W 相对 Pair 的配对差值','',
             '负值表示加权误差更低。区间为按种子配对差值计算的 t 区间，反映同一测试集上初始化的变动。','',
             '| 条件 | 种子 | 指标 | 配对差均值 ± SD (m) | 95% 区间 (m) | 改善种子 |',
             '| --- | --- | --- | ---: | ---: | ---: |'])
for r in groups:
    text.append(f"| {STATES[r['condition']]} | {r['seeds']} | {r['metric']} | {r['mean_m']:+.4f} ± {r['sd_m']:.4f} | "
                f"[{r['ci_low_m']:+.4f}, {r['ci_high_m']:+.4f}] | {r['improved']}/{r['n']} |")
text.extend(['','## 新增种子的复现结果',''])
for state in STATES:
    v=[r for r in groups if r['condition']==state and r['seeds']=='13–19']
    text.append(f"- {STATES[state]}新增七个种子的 MDE、P95 平均差分别为 {v[0]['mean_m']:+.4f} m、"
                f"{v[1]['mean_m']:+.4f} m，分别有 {v[0]['improved']}/7、{v[1]['improved']}/7 个种子改善。")
text.extend(['','[逐种子指标](per_seed_metrics.csv) · [配对差值](paired_deltas.csv) · '
             '[配对汇总](paired_summary.csv) · [逐种子图](paired_seed_deltas.png)',''])
(root/'S6D_EXPANDED_REPORT.md').write_text('\n'.join(text),encoding='utf-8')
print('Verified 18 archived and 42 new results',flush=True)
