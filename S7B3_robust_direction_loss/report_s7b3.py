"""Summarize the locked three-seed S7-B3 study and make paired diagnostics."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
root=here/'run01'
cfg=json.loads((here/'config.json').read_text())
states=cfg['conditions']
screens=cfg['screens']
seeds=cfg['seeds']
kinds=['MSE','Huber','Cauchy']
words=['实测','0 dB','混合 SNR','AP 独立 SNR']
tags=['Measured','0 dB','Mixed packet','AP independent']
colors=['#5c6476','#007d68','#a64e21']


def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def save(name,rows):
    with (root/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(rows,key):
    return np.array([float(r[key]) for r in rows])


def mean(rows,key):
    return number(rows,key).mean()


def select(rows,**filters):
    return [r for r in rows if all(r[k]==v for k,v in filters.items())]


def finish(fig,file):
    for ax in fig.axes:
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(root/file,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def analyze():
    scores=read('per_seed_metrics')
    manifest=read('scan_manifest')
    assert len(manifest)==168 and len(scores)==72
    diagnostic=read('residual_gradients')
    assert len(diagnostic)==144
    seedscores={(r['state'],r['screen'],r['kind'],int(r['seed'])):r for r in scores}
    assert len(seedscores)==72
    for state in states:
        for m in screens:
            for z in seeds:
                group=[seedscores[state,m,k,z] for k in kinds]
                assert len({r['triplets'] for r in group})==len({r['mask_sha256'] for r in group})==1
    stats,paired,extra=[],[],[]
    for state in states:
        for mask in screens:
            for k in kinds:
                base=dict(state=state,screen=mask,kind=k)
                for mode in ['own','fixed_MSE']:
                    d=select(diagnostic,mode=mode,**base)
                    assert len(d)==3
                    fields=['n','median','mean_abs','p90','p95','p99','rms','avg_loss','abs_grad','grad_xy',
                            'tail_rate','tail_loss_share','tail_grad_share','tail_xy_share',
                            'angle_rate','angle_loss_share','angle_grad_share','angle_xy_share']
                    stats.append(dict(**base,mode=mode,**{key:mean(d,key) for key in fields}))
                for z in seeds:
                    r=seedscores[state,mask,k,z]
                    mse=seedscores[state,mask,'MSE',z]
                    wide=seedscores[state,'Uniform','MSE',z]
                    delta=float(r['MDE'])-float(mse['MDE'])
                    extra.append(dict(**base,seed=z,delta_vs_same_MSE=delta,
                                     delta_vs_uniform_MSE=float(r['MDE'])-float(wide['MDE']),
                                     delta_P95_vs_uniform_MSE=float(r['P95'])-float(wide['P95'])))
                sub=select(read('paired_vs_mse'),**base)
                assert len(sub)==3
                gain=-mean(sub,'delta_MDE')
                pct=gain/mean(sub,'baseline_MDE')
                wins=int((number(sub,'delta_MDE')<0).sum())
                p95=mean(sub,'delta_P95')
                practical=bool(gain>=cfg['practical_min_m'] and pct>=cfg['practical_fraction']
                               and p95<=cfg['p95_tolerance'] and wins>=2)
                paired.append(dict(**base,delta_MDE=-gain,delta_P95=p95,delta_sd=number(sub,'delta_MDE').std(ddof=1),
                                   paired_wins=wins,relative_gain=pct,meets_practical_check=practical))
    save('gradient_summary',stats)
    save('paired_summary',paired)
    save('interaction_by_seed',extra)
    assert not any(r['meets_practical_check'] for r in paired)
    return scores,stats,paired


def figures(scores,stats,paired):
    fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout='constrained',sharex=True,sharey=True)
    for ax,mask in zip(axs.T,screens):
        for a,k in zip(ax,kinds[1:]):
            a.axhline(0,color='#344352',lw=1)
            a.axhline(-3,color='#ad5b34',ls='--',lw=1)
            for i,s in enumerate(states):
                point=select(read('paired_vs_mse'),state=s,screen=mask,kind=k)
                v=number(point,'delta_MDE')*100
                a.scatter(i+np.array([-.1,0,.1]),v,s=35,color=colors[kinds.index(k)])
                a.scatter(i,v.mean(),marker='_',s=380,c='#1b2433',zorder=4)
            a.set(title=f'{mask} · {k} vs MSE',ylabel='Paired MDE change (cm)',
                  xticks=range(4),xticklabels=tags,ylim=(-3.4,3.4))
            a.tick_params(axis='x',labelsize=8)
    fig.suptitle('Direct localization · negative values favor robust losses · bars mark means')
    finish(fig,'paired_effects.png')
    fig,ax=plt.subplots(2,4,figsize=(13.4,6.1),layout='constrained',sharex=True,sharey=True)
    with np.load(root/'absolute_residuals.npz') as d:
        for i,m in enumerate(screens):
            for j,s in enumerate(states):
                a=ax[i,j]
                for k,col in zip(kinds,colors):
                    e=np.sort(np.concatenate([d[f'{s}__{m}__{k}__{z}'] for z in seeds]))
                    a.step(e,1-np.arange(len(e))/len(e),where='post',c=col,lw=1.4,label=k)
                a.set(yscale='log',xlim=(0,1.9),ylim=(.00005,1.2),xlabel='Absolute cosine residual')
                a.axvline(.25,c='#647082',ls='--',lw=.8)
                if not i:a.set_title(tags[j])
                if not j:a.set_ylabel(f'{m}\nFraction above threshold')
    ax[0,0].legend(fontsize=8)
    finish(fig,'residual_tails.png')
    fig,ax=plt.subplots(1,3,figsize=(12,4.2),layout='constrained',sharey=True)
    for a,key,title in zip(ax,['angle_loss_share','angle_grad_share','angle_xy_share'],
                           ['Share of loss','Share of absolute residual gradient','Share of coordinate gradient norms']):
        for k,col in zip(kinds,colors):
            values=[100*mean(select(stats,mode='fixed_MSE',screen=m,kind=k),key) for m in screens]
            a.bar(np.arange(2)+.24*(kinds.index(k)-1),values,.22,color=col,label=k)
        a.set(xticks=[0,1],xticklabels=screens,title=title,ylim=(0,70))
    ax[0].set_ylabel('Contribution (%)')
    ax[0].legend(fontsize=8,ncol=3)
    fig.suptitle('Same MSE chart · selected AP observations with projection error >10°')
    finish(fig,'outlier_effects.png')


def report(scores,stats,paired):
    runs=read('summary')
    lines=['# S7-B3 鲁棒方向几何损失实验','',
           '**三种子结果支持保留 MSE。** 在 Adaptive-Floor 下，Huber 与 Cauchy 对四种条件等权平均的定位误差分别减少 0.6 mm 和 1.8 mm。'
           '在 0 dB 下两者都降低约 4.6 mm，但在混合 SNR 下分别增加 3.2 mm 和 5.9 mm。鲁棒损失限制了异常观测的梯度贡献，跨场景定位收益较小，方向覆盖增加后也未呈现一致的额外收益。','',
           '## 设计与验证','',
           '使用 S7-B2 锁定的 Uniform 与 Adaptive-Floor 两种二值 AP 掩码。16,681 条 stride5 记录的原始索引、时间戳、采集文件和划分逐项对齐。'
           '实测与 0 dB 复用同档 Local 输入，混合组每条记录的四个 AP 共享一档，独立组逐 AP 抽档。'
           'M2 水平估计、D2 网络、时间三元组、方向损失系数 5、Adam 和 100 轮训练沿用 S7-B2。'
           '固定 seed 10–12。复用的 MSE 基线逐种子重推，核对掩码摘要、首轮三元组摘要和保存坐标。','',
           '残差 r 为预测坐标对应的水平轴方向余弦减去 CSI 估计值。逐观测损失采用以下形式，按原批次有效观测数归一化。','',
           '- MSE 为 r²。','- Huber 在 |r| ≤ c 时为 r²，超过时为 2c|r| − c²。','- Cauchy 为 c² ln(1 + r²/c²)。','',
           '三式在原点二阶导数都为 2，保留小误差区的监督强度。鲁棒项在大残差处的衰减仍会改变总梯度。'
           '训练子集 10,676 条，验证集 2,669 条。每个尺度取四条件、两种掩码及三个种子的 24 项验证 MDE 均值，P95 用于并列。'
           '锁定后按原 13,345 条训练记录拟合，直接在 3,336 条原测试记录上评价绝对坐标。','',
           '| 验证损失 | 尺度 | MDE (m) | P95 (m) |','| --- | ---: | ---: | ---: |']
    for r in read('validation_summary'):
        lines.append(f"| {r['kind']} | {r['scale']} | {float(r['MDE']):.4f} | {float(r['P95']):.4f} |")
    lines+=['','Huber 锁定 0.4，Cauchy 锁定 0.8。Cauchy 的最优候选位于本次搜索上界。','',
            '## 同种子配对定位结果','',
            '每个场景都用相同筛选和相同种子的 MSE 作配对对照。实际改善参考为平均 MDE 同时降低至少 3 cm 和 5%，'
            'P95 增加至多 3 cm，至少 2/3 个种子改善。16 个鲁棒损失与基线的组间比较都未达标，实验止于三种子。'
            '十种子 S7-B2 的均值与本轮三种子的均值可有差别。SD 是种子间样本标准差。','',
            '| 条件 | 掩码 | 损失 | MDE ± SD (m) | P95 ± SD (m) | TW | CT | KS | RD | 镜像 | 相对 MSE 的 MDE 变化 (cm) | 改善种子 |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r,p in zip(runs,paired):
        idx=[r['state'],r['screen'],r['kind']]
        assert [p[k] for k in ('state','screen','kind')]==idx
        vals=[f"{float(r[k+'_mean']):.4f} ± {float(r[k+'_sd']):.4f}" for k in ('MDE','P95')]
        vals += [f"{float(r[k+'_mean']):.4f}" for k in ('TW','CT','KS','RD')]
        vals += [r['mirrors']+'/3',f"{p['delta_MDE']*100:+.2f}" if idx[2]!='MSE' else '—',
                 f"{p['paired_wins']}/3" if idx[2]!='MSE' else '—']
        lines.append('| '+' | '.join([words[states.index(idx[0])],idx[1],idx[2],*vals])+' |')
    lines+=['','![配对误差](paired_effects.png)','',
            '## 覆盖变化与鲁棒损失的额外收益','',
            '离线将 CSI 水平投影角与真实三维方向在阵列水平轴上的投影角比较，绝对误差大于 10° 的观测记为异常。'
            '真实坐标只参与离线分析和验证评分。新增和剔除均相对 Uniform 逐条匹配。','',
            '| 条件 | AP 覆盖 Uniform → Adaptive-Floor | ≥2 AP 记录 | 新增 / 剔除观测 | 新增观测异常率 | 全部入选异常率变化 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    health=read('observation_health')
    for s,tag in zip(states,words):
        a,b=[select(health,state=s,screen=m,group='selected')[0] for m in screens]
        t=select(health,state=s,screen=screens[1])
        add,drop=t[1:]
        vals=[f"{float(a[k]):.1%} → {float(b[k]):.1%}" for k in ('coverage','record_ge2','wrong_fraction')]
        lines.append(f"| {tag} | {vals[0]} | {vals[1]} | {add['observations']} / {drop['observations']} | {float(add['wrong_fraction']):.1%} | {vals[2]} |")
    lines+=['','实测条件下，自适应掩码还剔除了一批错误比例高的观测。0 dB 则主要增加观测。两种筛选在不同场景下会同时改变质量和数量。','',
            '## 异常观测的损失和梯度占比','',
            '先固定每个 MSE 模型的测试坐标和掩码，再逐项替换惩罚函数，隔离损失函数自身的影响。表中对四条件和三个种子等权平均。'
            '方向梯度按 |∂ρ/∂r| 求和，坐标梯度按每条 AP 观测的 ‖∂ρ/∂(x,y)‖₂ 求和，分母为全部入选观测的对应总量。'
            '这两项度量各条观测的影响强度。不同 AP 的梯度相加时可能互相抵消。','',
            '| 掩码 | 损失 | 角误差 >10° 占比 | 贡献损失 | 贡献方向梯度 | 贡献坐标梯度 | |r| >0.25 占比 | 该尾部方向梯度份额 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines[-2]=lines[-2].replace('| |r|','| 绝对残差')
    for m in screens:
        for k in kinds:
            d=select(stats,screen=m,kind=k,mode='fixed_MSE')
            v=[f'{mean(d,f):.2%}' for f in ('angle_rate','angle_loss_share','angle_grad_share','angle_xy_share','tail_rate','tail_grad_share')]
            lines.append('| '+' | '.join([m,k,*v])+' |')
    lines+=['','![固定预测的梯度对照](outlier_effects.png)','',
            '## 各模型自身的方向残差分布','',
            '每个模型使用自身测试预测计算绝对方向余弦残差，虚线标出 0.25。各分位数、离线异常标记和实际训练时抽样的参数梯度见逐种子表。','',
            '![残差分布](residual_tails.png)','',
            '同一数据、同一噪声日程上的三个种子主要反映初始化和训练采样波动。全部 72 份预测的镜像和坍塌次数均为 0。','',
            '[训练参数](config.json) · [验证汇总](validation_summary.csv) · [定位和结构指标](summary.csv) · [逐种子指标](per_seed_metrics.csv) · '
            '[方向残差与梯度](residual_gradients.csv) · [覆盖率](observation_health.csv) · [配对差值](paired_vs_mse.csv) · [跨掩码对照](interaction_by_seed.csv)','']
    assert all(not int(r['mirrors']) and not int(r['collapsed']) for r in runs)
    (root/'S7B3_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    scores,stats,pairs=analyze()
    figures(scores,stats,pairs)
    report(scores,stats,pairs)
