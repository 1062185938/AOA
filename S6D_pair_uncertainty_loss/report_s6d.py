"""Evaluate held-out charts, weight statistics, and the paired S6D outcome."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path('../S6C_snr_robustness').resolve()))
from evaluate_s6c import init, score, verify


METHODS=('D2-U2','D2-Pair','D2-Pair-W')
COLORS=('#2d6791','#718095','#158067')
METRICS=('MDE','P95','TW','CT','KS')
STATES={'measured':'实测 Local','snr10':'10 dB'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(path,data):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def arrays(path):
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def evaluate(root):
    history=read(root/'training_complete.json')
    settings=read('../S5B_joint_training/config.json')
    ids=arrays(root/'split_indices.npz')['test']
    truth=np.load(Path(settings['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    init(ids,truth)
    verify(root)
    stats,loss,reference=[],[],[]
    chart={}
    for r in history['rows']:
        path=Path(r['path'])
        pred=arrays(path/'test_prediction.npz')
        np.testing.assert_array_equal(pred['index'],ids)
        xy=pred['xy']
        assert np.isfinite(xy).all() and xy.shape==(3336,2)
        stat=score(xy)
        stats.append({**r,**stat})
        chart[r['condition'],r['method'],r['seed']]=xy
        trace=np.array([[float(v[k]) for k in ('total','triplet','h')] for v in rows(path/'loss.csv')])
        assert trace.shape==(100,3) and np.isfinite(trace).all()
        np.testing.assert_allclose(trace[:,0],trace[:,1]+5*trace[:,2],atol=1e-6,rtol=1e-5)
        initial=rows(path/'gradients.csv')[0]
        loss.append(dict(**r,first_epoch_geometry=float(trace[0,2]),last_epoch_geometry=float(trace[-1,2]),
                         first_batch_grad_triplet=float(initial['grad_triplet']),
                         first_batch_grad_geometry_scaled=5*float(initial['grad_h'])))
        if r['method']=='D2-U2':
            source=Path('../S6B2_soft_quality/run01/formal')/r['condition']/'U2'/f"seed{r['seed']}"/'prediction.npz'
            former=arrays(source)
            np.testing.assert_array_equal(former['index'],ids)
            former_error=np.linalg.norm(former['xy']-truth,axis=-1)
            reference.append(dict(condition=r['condition'],seed=r['seed'],repeat_MDE_m=stat['MDE'],
                                  archive_MDE_m=float(former_error.mean(dtype=np.float64)),
                                  max_coordinate_difference_m=float(np.abs(xy-former['xy']).max())))
    assert len(stats)==18
    seeds=[10,11,12]
    truth_xy=np.stack([[[chart[s,m,k] for k in seeds] for m in METHODS] for s in STATES])
    np.savez_compressed(root/'test_predictions.npz',conditions=list(STATES),methods=METHODS,seeds=seeds,
                        test=ids,xy=truth_xy,true_xy=truth,error_m=np.linalg.norm(truth_xy-truth,axis=-1))
    write(root/'per_seed_metrics.csv',stats)
    write(root/'loss_scale.csv',loss)
    write(root/'archived_u2_reference.csv',reference)
    index={(r['condition'],r['method'],r['seed']):r for r in stats}
    summary,pairs=[],[]
    for state in STATES:
        for method in METHODS:
            rr=[index[state,method,k] for k in seeds]
            notes=dict(condition=state,method=method,seeds=len(rr),mirrored=sum(r['orientation']=='reflected' for r in rr))
            for metric in METRICS:
                vals=np.asarray([r[metric] for r in rr])
                notes.update({metric+'_mean':float(vals.mean()),metric+'_sd':float(vals.std(ddof=1))})
            summary.append(notes)
        for reference,method in (('D2-U2','D2-Pair'),('D2-U2','D2-Pair-W'),('D2-Pair','D2-Pair-W')):
            for k in seeds:
                a,b=index[state,reference,k],index[state,method,k]
                pairs.append(dict(condition=state,reference=reference,method=method,seed=k,
                                  **{f'delta_{key}':b[key]-a[key] for key in METRICS}))
    write(root/'summary.csv',summary)
    write(root/'paired_deltas.csv',pairs)
    return summary,pairs


def save(fig,path):
    for ax in fig.axes:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.savefig(path,dpi=174,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def weights(root):
    data=arrays(root/'pair_weights.npz')
    w=data['weight']
    gate=data['u2']
    assert w.shape==(2,16681,4,6)
    tolerance=w.shape[-1]*np.finfo(w.dtype).eps
    np.testing.assert_allclose(w.sum(axis=-1),1.,atol=tolerance,rtol=0)
    assert (w>0).all()
    table=[]
    fig,axes=plt.subplots(1,2,figsize=(9.7,4),layout='constrained')
    for i,state in enumerate(data['conditions']):
        for split in ('train','validation','test'):
            ids=data[split]
            use=gate[i,ids]
            vals=w[i,ids][use]
            comp=6*vals
            eff=1/np.square(vals).sum(axis=-1)
            limits=np.percentile(comp,[5,50,95])
            table.append(dict(condition=state,split=split,qualified_ap=int(use.sum()),
                              ap_coverage=float(use.mean()),mean_effective_pairs=float(eff.mean()),
                              min_effective_pairs=float(eff.min()),normalized_vs_equal_p05=float(limits[0]),
                              normalized_vs_equal_p50=float(limits[1]),normalized_vs_equal_p95=float(limits[2]),
                              max_relative_weight=float(comp.max())))
            if split=='test':
                for ax,arr in zip(axes,(comp.ravel(),eff)):
                    x=np.sort(arr)
                    ax.plot(x,np.arange(1,len(x)+1)/len(x),color=COLORS[0 if i==0 else 2],
                            label='Measured' if state=='measured' else '10 dB')
    axes[0].axvline(1,color='#65788a',ls=':',lw=1)
    axes[1].axvline(6,color='#65788a',ls=':',lw=1)
    axes[0].set(xlabel='Pair weight relative to equal',ylabel='CDF',title='Weight distribution on U2 APs')
    axes[1].set(xlabel='Effective number of pairs',title='Within-AP concentration')
    axes[0].legend()
    save(fig,root/'pair_weight_distribution.png')
    write(root/'weight_summary.csv',table)
    return table


def plot_positions(root):
    tests=arrays(root/'test_predictions.npz')
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout='constrained')
    for i,state in enumerate(tests['conditions']):
        for j,m in enumerate(tests['methods']):
            x=np.sort(tests['error_m'][i,j].ravel())
            axes[i].plot(x,np.arange(1,len(x)+1)/len(x),color=COLORS[j],label=m)
        axes[i].set(title='Measured Local' if state=='measured' else '10 dB Local',xlabel='Absolute position error (m)')
    axes[0].set_ylabel('CDF')
    axes[1].legend(fontsize=8)
    save(fig,root/'position_cdf.png')


def report(root,plan,summary,pairs,weight):
    lookup={(r['condition'],r['method']):r for r in summary}
    text=[
        '# S6D · 逐阵元对固定方差加权几何损失', '',
        '**逐对等权的平均定位误差低于原 D2-U2。固定逆方差加权进一步降低了平均 MDE，但逐种子效果不一致。** '
        '实测组加权后 2/3 个种子改善，10 dB 组只有 1/3 个种子改善。两档的三种子结果不足以确认稳定收益。', '',
        '复用实测 Local 与同一 10 dB 加噪 Local 的原 stride5 记录、U2 掩码和 13 抽头幅度输入。'
        'FCNet、三元组、几何项系数 5、100 轮训练和 seed 10–12 保持一致。'
        '使用 10,676 条训练记录重训验证候选，2,669 条验证记录只用于离线选参。'
        '锁定参数后在原 13,345 条正式训练记录上重训，使用原 3,336 条测试记录评价未对齐绝对坐标。', '',
        '## 损失与尺度', '',
        '| 方法 | 每个有效 AP 的方向几何项 |',
        '| --- | --- |',
        '| D2-U2 | 预测水平余弦与 M2 等权融合余弦的平方差。 |',
        '| D2-Pair | 分别计算六对水平阵元余弦的平方差，每对权重 1/6。 |',
        '| D2-Pair-W | 保留相同六对残差，按固定逆方差在 AP 内归一。 |', '',
        '各组使用同一个 AP 中心与水平轴计算候选位置的预测方向余弦。'
        '逐对观测来自 S6-A，同一方向估计器先对各对独立拟合。三个损失都在方向余弦域计算。'
        '把逐对相位拟合残差 RMSE 从度转为弧度，再除以阵列相位尺度 2πf₀d/c，平方得到余弦平方单位的 R_p。', '',
        '固定方差定义为 β + γR_p，权重为对应逆方差除以同 AP 六个逆方差之和。'
        'AP 内归一后，比例系数只通过 β/γ 起作用，因此固定 γ = 1。'
        '各组按批内 U2 有效 AP 数归一。每个 AP 的系数和一致，零掩码时损失和梯度均为零。'
        '六对目标相同时，逐对等权与原单目标损失及梯度一致，已通过数值核验。'
        '由于权重固定，逐对平方差对模型的梯度等价于在余弦域对六个已估计方向做加权均值后求平方差。', '',
        '## 验证选参', '',
        '用实测、10 dB 和三个种子的验证 MDE 取等权平均，P95 用作次级排序。两档共用一组参数。'
        f"验证锁定的 β = {plan['beta']:.6g}，γ = {plan['gamma']:g}，对应的余弦标准差下限为 {plan['floor_q']:g}。"
        '真实 UE 坐标用于离线比较验证和测试误差，逐对权重由 CSI 残差和已知阵列参数计算。', '',
        '## 三种子测试结果', '',
        '| 条件 | 方法 | MDE ± SD (m) | P95 ± SD (m) | TW | CT | KS |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |'
    ]
    for state in STATES:
        for method in METHODS:
            r=lookup[state,method]
            text.append(f"| {STATES[state]} | {method} | {r['MDE_mean']:.3f} ± {r['MDE_sd']:.3f} | "
                        f"{r['P95_mean']:.3f} ± {r['P95_sd']:.3f} | "
                        f"{r['TW_mean']:.4f} | {r['CT_mean']:.4f} | {r['KS_mean']:.4f} |")
    text.extend(['','逐种子的 TW、CT、KS、RD 和各指标 SD 见汇总 CSV。','',
                 '### 固定方差加权对逐对等权',''])
    for state in STATES:
        comp=[p for p in pairs if p['condition']==state and p['reference']=='D2-Pair' and p['method']=='D2-Pair-W']
        delta=np.array([r['delta_MDE'] for r in comp])
        tail=np.array([r['delta_P95'] for r in comp])
        w=next(r for r in weight if r['condition']==state and r['split']=='test')
        text.append(f"- **{STATES[state]}** 的加权组相对逐对等权，MDE 配对差为 "
                    f"{delta.mean():+.3f} ± {delta.std(ddof=1):.3f} m，{(delta<0).sum()}/3 个种子改善。"
                    f"P95 配对差为 {tail.mean():+.3f} ± {tail.std(ddof=1):.3f} m。"
                    f"平均有效阵元对数为 {w['mean_effective_pairs']:.2f}，"
                    f"权重相对等权的 P05 / P50 / P95 为 {w['normalized_vs_equal_p05']:.2f} / "
                    f"{w['normalized_vs_equal_p50']:.2f} / {w['normalized_vs_equal_p95']:.2f}。")
    text.extend(['','相邻阵元对共享阵元，拟合残差也可能含有传播造成的相位变化。'
                 '定位结果的稳定性判断限于这三组初始化、固定场景划分和同一 10 dB 噪声实现。','',
                 '[验证候选](validation_scan.csv) · [选参汇总](validation_summary.csv) · [测试汇总](summary.csv) · '
                 '[逐种子配对](paired_deltas.csv) · [权重统计](weight_summary.csv) · [损失和梯度尺度](loss_scale.csv)', '',
                 '[定位误差 CDF](position_cdf.png) · [逐阵元对权重分布](pair_weight_distribution.png)',''])
    (root/'S6D_REPORT.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    root=Path(read('config.json')['output'])
    plan=read(root/'locked_plan.json')
    assert plan['selected_on_validation_only'] and not read(root/'training_complete.json')['training_uses_ue_labels']
    summary,pairs=evaluate(root)
    weight=weights(root)
    plot_positions(root)
    report(root,plan,summary,pairs,weight)
    print('Saved verified S6D_REPORT.md, weight distributions and paired test files',flush=True)
