"""Generate the SNR robustness report from the frozen predictions and coverage tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METHODS=('B1','P2','D2-U0','D2-U2')
LABELS={'measured':'实测','snr30':'30 dB','snr20':'20 dB','snr15':'15 dB','snr10':'10 dB','snr5':'5 dB','snr0':'0 dB',
        'rep10':'10 dB 独立','rep5':'5 dB 独立'}
COLORS=('#6b7280','#bf722b','#2a79a6','#137b68')


def config(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path,data):
    with path.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def num(s):
    return float(s) if s not in ('',None) else np.nan


def save(fig,path):
    for a in fig.axes:
        a.set_axisbelow(True)
        a.grid(alpha=.22)
        for key in ('right','top'):
            a.spines[key].set_visible(False)
    fig.savefig(path,dpi=177,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def curves(root,states,by):
    x=np.arange(len(states))
    labels=['Measured',*[LABELS[s].split()[0] for s in states[1:]]]
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    for i,proto in enumerate(('matched','cross')):
        for j,metric in enumerate(('MDE','P95')):
            a=axes[i,j]
            for m,c in zip(METHODS,COLORS):
                mean=np.array([num(by[proto,s,m][f'{metric}_mean']) for s in states])
                sd=np.array([num(by[proto,s,m][f'{metric}_sd']) for s in states])
                a.plot(x,mean,marker='o',lw=1.6,color=c,label=m,ls='--' if m=='B1' else '-')
                a.fill_between(x,np.maximum(.06,mean-sd),mean+sd,alpha=.10,color=c)
            a.set(title=('Matched training and test' if i==0 else 'Measured model across SNR')+f' · {metric}',
                  ylabel=f'{metric} (m)', xticks=x,xticklabels=labels,yscale='log')
    axes[0,0].legend(fontsize=8)
    save(fig,root/'position_snr_curves.png')
    fig,axes=plt.subplots(2,4,figsize=(14,6.1),layout='constrained')
    for i,proto in enumerate(('matched','cross')):
        for j,metric in enumerate(('TW','CT','KS','RD')):
            a=axes[i,j]
            for m,c in zip(METHODS,COLORS):
                a.plot(x,[num(by[proto,s,m][f'{metric}_mean']) for s in states],marker='o',color=c,
                       lw=1.5,label=m,ls='--' if m=='B1' else '-')
            a.set(title=f'{proto.capitalize()} · {metric}',xticks=x,xticklabels=labels)
    axes[0,0].legend(fontsize=8)
    save(fig,root/'structure_snr_curves.png')


def coverage_figure(root,states,coverage,health):
    fig,axes=plt.subplots(1,2,figsize=(10,3.75),layout='constrained')
    x=np.arange(len(states))
    labels=['Measured',*[LABELS[s].split()[0] for s in states[1:]]]
    for method,color in zip(('U0','U2'),COLORS[2:]):
        axes[0].plot(x,[num(coverage[s,'test',method]['coverage']) for s in states],
                     marker='o',color=color,label=method)
        ratios=[]
        for s in states:
            v=[r for r in health if r['state']==s and r['method']==f'D2-{method}']
            ratios.append(sum(int(r['empty_batches']) for r in v)/sum(int(r['steps']) for r in v))
        axes[1].plot(x,ratios,marker='o',color=color,label=method)
    axes[0].set(title='Directional observation coverage',ylabel='Fraction of test AP observations')
    axes[1].set(title='First / last epoch: empty direction batches',ylabel='Fraction of training batches')
    for a in axes:
        a.set(xticks=x,xticklabels=labels)
        a.legend()
    save(fig,root/'coverage_and_zero_direction.png')


def independent(root,cfg,scores):
    lookup={(r['protocol'],r['test'],r['method'],int(r['seed'])):r for r in scores}
    result=[]
    for rep,db in cfg['independent_conditions'].items():
        main=f'snr{db}'
        for proto in ('matched','cross'):
            for m in METHODS:
                a=[lookup[proto,main,m,s] for s in cfg['independent_seeds']]
                b=[lookup[proto,rep,m,s] for s in cfg['independent_seeds']]
                result.append(dict(protocol=proto,state=main,replicate=rep,method=m,seeds=len(a),
                                   primary_mde=float(np.mean([num(r['MDE']) for r in a])),
                                   independent_mde=float(np.mean([num(r['MDE']) for r in b])),
                                   primary_p95=float(np.mean([num(r['P95']) for r in a])),
                                   independent_p95=float(np.mean([num(r['P95']) for r in b]))))
    write_csv(root/'independent_noise_check.csv',result)
    return result


def report(root,cfg,by,coverage,health,rep,pairs):
    states=list(cfg['main_conditions'])
    zeros={}
    for state in (*states,*cfg['independent_conditions']):
        zeros[state]={m:max(float(r['max_epoch_direction_loss']) for r in health
                            if r['state']==state and r['method']==f'D2-{m}')==0 for m in ('U0','U2')}
    mde=lambda proto,state,method:num(by[proto,state,method]['MDE_mean'])
    ten_before=mde('matched','snr10','D2-U0')
    ten_after=mde('matched','snr10','D2-U2')
    cross_ten=mde('cross','snr10','D2-U2')
    cross_zero=mde('cross','snr0','D2-U2')
    text=[
        '# S6C · SNR 鲁棒性', '',
        f'**10 dB 同档训练下，U2 将 D2 的 MDE 从 {ten_before:.3f} m 降至 {ten_after:.3f} m。** '
        f'实测训练的 D2-U2 在 10 dB 和 0 dB 的跨档 MDE 分别为 {cross_ten:.3f} m 和 {cross_zero:.3f} m。'
        '低噪声训练可建立绝对坐标约束，极低 SNR 下从头训练的关键则是该档数据能否提供方向监督。', '',
        '沿用 Local 预处理、M2 等权方向估计、原 16,681 条 stride5 记录及原训练／验证／测试划分。'
        '四组为 B1 时间三元组、P2、D2-U0 原 Q1 与 D2-U2 两项相位一致性门限。正式比较聚焦二值筛选。'
        'D2 固定方向损失权重 5，U0 阈值为 0.90 / 0.80 / 10 dB，U2 只保留前两项。'
        '噪声按 S6-A 的带内 AP 功率定义注入，每档仍独立做 AP 公共 STO 校正。'
        '先用 seed 10、11 在实测、10 dB、0 dB 做完整训练检查，再运行正式 seed 10–19。'
        '独立噪声复核为 10 dB 和 5 dB，使用 seed 10–12，并与主实现的相同三个种子配对。'
        '实测 P2、实测 D2-U0/U2 以及 10 dB D2-U0/U2 复用归档模型，所有复用预测逐值重放。'
        '其余模型沿用原 100 轮、每轮 134 步、三元组顺序和超参数。测试结果用于评价。', '',
        '## 同档训练与跨 SNR 测试', '',
        '表中指标为十种子均值 ± SD，单位为米。跨档使用实测训练模型和对应噪声档的测试特征。'
        'B1 的绝对坐标系任意，B1 的 MDE、P95 和手性仅作原样输出诊断。'
        '结构指标采用原工程口径，TW 和 CT 使用 5% 的测试记录作为邻域，RD 使用 20 个箱。', ''
    ]
    for proto in ('matched','cross'):
        text.extend(['### 同档训练与测试' if proto=='matched' else '### 实测训练模型跨 SNR 测试','',
                     '| 条件 | 方法 | MDE | P95 | TW / CT / KS / RD | 镜像 / 已判定 |',
                     '| --- | --- | ---: | ---: | ---: | ---: |'])
        for state in states:
            for m in METHODS:
                r=by[proto,state,m]
                display=lambda k:f"{num(r[f'{k}_mean']):.3f} ± {num(r[f'{k}_sd']):.3f}"
                struct=' / '.join(f"{num(r[f'{k}_mean']):.3f}" for k in ('TW','CT','KS','RD'))
                text.append(f"| {LABELS[state]} | {m} | {display('MDE')} | {display('P95')} | "
                            f"{struct} | {r['reflected']} / {10-int(r['orientation_undefined'])} |")
        text.append('')
    text.extend(['## 方向覆盖与零损失检查','',
                 '| 条件 | U0 / U2 训练 AP 覆盖率 | U0 / U2 测试 AP 覆盖率 | U0 / U2 方向损失全程为零 |',
                 '| --- | ---: | ---: | --- |'])
    for state in zeros:
        pct=lambda split:' / '.join(f"{num(coverage[state,split,k]['coverage']):.2%}" for k in ('U0','U2'))
        flags=' / '.join('是' if zeros[state][m] else '否' for m in ('U0','U2'))
        text.append(f'| {LABELS[state]} | {pct("original_train")} | {pct("test")} | {flags} |')
    text.extend(['', '全训练集方向掩码为空时，D2 的方向损失为零，训练目标退化为 B1。'
                 '0 dB 初步实验逐种子核查了无方向监督时的 D2 和 B1 权重推理结果。'
                 '正式对其余满足同一条件的组合复用原 B1 预测，详见逐种子来源字段。'
                 'B1 与退化后的 D2 可以保留局部结构，同时其输出绝对坐标缺少方向约束。', '',
                 '## 独立噪声实现', '',
                 '两个实现使用同一批记录和共同的三个模型种子。下表报告 D2-U2 相对 D2-U0 的平均配对 MDE 差，负值表示改善。', '',
                 '| 条件 | 协议 | 主噪声 ΔMDE（同三种子） | 独立噪声 ΔMDE |',
                 '| --- | --- | ---: | ---: |'])
    rep_lookup={(r['protocol'],r['state'],r['method']):r for r in rep}
    for c in ('snr10','snr5'):
        for p in ('matched','cross'):
            u2=rep_lookup[p,c,'D2-U2']
            u0=rep_lookup[p,c,'D2-U0']
            text.append(f"| {LABELS[c]} | {p} | {u2['primary_mde']-u0['primary_mde']:+.3f} m | "
                        f"{u2['independent_mde']-u0['independent_mde']:+.3f} m |")
    text.extend(['','## 关键对照',''])
    for c in ('snr15','snr10','snr5','snr0'):
        summary=[]
        for p in ('matched','cross'):
            delta=[num(r['delta_MDE']) for r in pairs if r['protocol']==p and r['test']==c
                   and r['method']=='D2-U2' and r['reference']=='D2-U0']
            summary.append(f'{p} 为 {np.mean(delta):+.3f} m（{sum(x<0 for x in delta)}/{len(delta)} 种子改善）')
        text.append(f"- **{LABELS[c]}** 的 U2 相对 U0，{'，'.join(summary)}。")
    text.extend(['','曲线对应原场景划分和合成 AWGN。独立复核改变噪声实现，沿用相同采集记录。', '',
                 '[逐种子指标](per_seed_metrics.csv) · [汇总及 SD](summary.csv) · [配对差值](paired_deltas.csv) · '
                 '[方向覆盖](direction_coverage.csv) · [训练方向损失诊断](training_direction_health.csv) · '
                 '[独立噪声复核](independent_noise_check.csv) · [初步实验](pilot_scores.csv)', '',
                 '[定位误差曲线](position_snr_curves.png) · [结构指标曲线](structure_snr_curves.png) · '
                 '[方向覆盖和零损失曲线](coverage_and_zero_direction.png)', ''])
    (root/'S6C_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    cfg=config('config.json')
    root=Path(cfg['output'])
    v=config(root/'evaluation_complete.json')
    assert v['full_training_manifest'] and v['total_rows']==608
    assert config(root/'pilot_complete.json')['pilot_not_used_to_select_parameters']
    stats=rows(root/'summary.csv')
    scores=rows(root/'per_seed_metrics.csv')
    health=rows(root/'training_direction_health.csv')
    pairs=rows(root/'paired_deltas.csv')
    assert len(scores)==608
    by={(r['protocol'],r['test'],r['method']):r for r in stats}
    coverage={(r['state'],r['split'],r['mask']):r for r in rows(root/'direction_coverage.csv')}
    states=list(cfg['main_conditions'])
    curves(root,states,by)
    coverage_figure(root,states,coverage,health)
    rep=independent(root,cfg,scores)
    report(root,cfg,by,coverage,health,rep,pairs)
    print('Saved S6C_REPORT.md and three comparison figures',flush=True)


if __name__=='__main__':
    main()
