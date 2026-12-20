"""Summarize the validation-only weight pilot and archive its evidence."""

import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import zipfile

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def read_csv(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(lines,head,data):
    lines.extend(['','| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',
                  *['| '+' | '.join(map(str,row))+' |' for row in data],''])


def main():
    cfg=json.loads(Path('config.json').read_text())
    root=Path(cfg['out'])
    verify=json.loads((root/'verified.json').read_text())
    assert verify['new_runs']==12 and verify['test_predictions_generated']==0
    data=read_csv(root/'validation_by_seed.csv')
    names=list(cfg['weights']);seeds=cfg['seeds']
    by={(r['method'],int(r['seed'])):r for r in data}
    assert set(by)=={(method,seed) for method in names for seed in seeds}|{('D2',10)}
    fields=('MDE','RMSE','median_m','P95')
    summary=[]
    for method in ('D2',*names):
        matched=[r for r in data if r['method']==method]
        summary.append(dict(method=method,lambda_b=float(matched[0]['lambda_b']),n=len(matched),
                       **{f'{k}_{w}':v for k in fields for w,v in zip(('mean','sd'),
                           (float(np.mean([float(r[k]) for r in matched])),
                            float(np.std([float(r[k]) for r in matched],ddof=1)) if len(matched)>1 else None))}))
    write_csv(root/'validation_summary.csv',summary)
    pairs=[]
    for a,b in [('D2',m) for m in names]+list(combinations(names,2)):
        for seed in seeds:
            if (a,seed) not in by or (b,seed) not in by:
                continue
            pairs.append(dict(reference=a,method=b,seed=seed,**{f'delta_{k}_m':float(by[b,seed][k])-float(by[a,seed][k]) for k in fields}))
    write_csv(root/'paired_differences.csv',pairs)
    ranked=sorted(summary[1:],key=lambda x:x['MDE_mean'])
    best=ranked[0]
    ref=by['D2',10]
    best_delta=float(by[best['method'],10]['MDE'])-float(ref['MDE'])
    med_spread=ranked[-1]['MDE_mean']-best['MDE_mean']
    lines=['# S5-C 补充　双边定位损失降权验证','',
           '新增四个双边定位权重，每个配置跑 seed 10、11、12，共 12 次训练。'
           '采用原 S5-B 的 10,676 条训练和 2,669 条验证记录，100 轮、107 步／轮。'
           '使用第 100 轮的原始二维输出直接计算验证误差。','',
           '$$L=L_t+\\lambda_b L_b+5L_h$$','',
           '网络、特征、Q1 水平筛选、AP 功率域、三元组调度和优化器均沿用 S5-B。'
           '框损失的权重为零。以原 S5-B 验证阶段的单种子批量后端逐种子执行，'
           '同一 seed 在四组中复用同一初始化及三元组顺序。全程只生成验证预测。','',
           '## 验证结果','']
    def metric(r,k):
        s=r[f'{k}_sd']
        return f'{r[f"{k}_mean"]:.4f}' if s is None else f'{r[f"{k}_mean"]:.4f} ± {s:.4f}'
    table(lines,['配置','λb','种子数','MDE（m）','RMSE（m）','中位误差（m）','P95（m）'],
          [[r['method'],f'{r["lambda_b"]:g}',r['n'],*[metric(r,k) for k in fields]] for r in summary])
    table(lines,['Seed','D2 MDE / P95','D7-a MDE / P95','D7-b MDE / P95','D7-c MDE / P95','D7-d MDE / P95'],
          [[s,*[f'{float(by[m,s]["MDE"]):.4f} / {float(by[m,s]["P95"]):.4f}' if (m,s) in by else '—'
                 for m in ('D2',*names)]] for s in seeds])
    lines.extend([f'四个新增配置中，平均 MDE 最低的是 **{best["method"]}，λb={best["lambda_b"]:g}**，'
                  f'四组的均值跨度为 **{med_spread:.4f} m**。该组在 seed 10 相对同一验证集的 D2，'
                  f'MDE 差为 **{best_delta:+.4f} m**。'
                  '这是三个种子以内的验证观察，D2 的权重也曾在这批验证记录上确定。','',
                  'D2 只找到同划分、同训练协议的 seed 10 存档，并从权重逐值重现了原验证预测。'
                  'D7 的 S5-C 正式存档将本验证集纳入了训练，因此本次没有将其用于验证比较。'
                  '在预算内可完整配对的是四个新增配置，相对 D2 的改善只有一个同种子参照。'
                  '这轮证据不足以确认相对 D2 的稳定收益，止于 12 次训练。','',
                  '[逐种子验证结果](run01/validation_by_seed.csv) · [汇总](run01/validation_summary.csv) · '
                  '[配对差](run01/paired_differences.csv) · [验证图](run01/validation_weights.png) · '
                  '[目标函数核对](run01/loss_checks.csv) · [训练日志](run01/training_loss.csv) · [锁定设置](run01/locked_design.json)'])
    report=Path('S5C_BILATERATION_WEIGHT_REPORT.md')
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')

    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),layout='constrained')
    for ax,k in zip(axes,('MDE','P95')):
        ax.scatter(0,float(ref[k]),marker='D',color='#252525',label='Archived D2 · seed 10',zorder=4)
        for seed,color in zip(seeds,('#0072B2','#D55E00','#009E73')):
            ax.plot(range(1,5),[float(by[m,seed][k]) for m in names],marker='o',color=color,label=f'Seed {seed}')
        ax.set(xticks=range(5),xticklabels=['0',*[f'{w:g}' for w in cfg['weights'].values()]],
               xlabel='Bilateration weight',ylabel=f'Validation {k} (m)')
        ax.grid(alpha=.24)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(root/'validation_weights.png',dpi=160)
    for name in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        assert Path(name).is_file(),name
    target=Path('S5C_BILATERATION_WEIGHT_VALIDATION.zip')
    files=[report,Path('config.json'),*sorted(Path('.').glob('*.py')),
           *sorted(p for p in root.rglob('*') if p.is_file())]
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            z.write(p,Path('S5C_bilateration_weight_validation')/p)
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist())==len(files) and z.testzip() is None
    print('Archive',len(files),target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main()
