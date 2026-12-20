"""Generate the quantitative S5-C report, figures and handoff archives."""

import csv
import hashlib
from pathlib import Path
import re
import zipfile

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


MAIN=['P2','D2','D4','D6','D6_CSI','D7','D8','D9']
JOIN=['D2','D7','D8','D9']
COLORS=dict(zip(MAIN,['#373737','#0072B2','#AB71AD','#00896D','#A47B00','#D05B31','#4F90A2','#8F4A85']))


def get(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def number(x):
    return float(x) if x not in ('',None) else np.nan


def m_sd(r,k,p=3):
    m,s=number(r[k+'_mean']),number(r[k+'_sd'])
    return f'{m:.{p}f} ± {s:.{p}f}' if np.isfinite(m) else '—'


def table(lines,head,data):
    lines.extend(['','| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',
                  *['| '+' | '.join(map(str,r))+' |' for r in data],''])


def save(fig,path):
    fig.savefig(path,dpi=145,bbox_inches='tight',pad_inches=.16,facecolor='white')
    plt.close(fig)


def plots(root):
    out=root/'figures'
    out.mkdir(exist_ok=True)
    with np.load(root/'predictions_and_errors.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    keys={m:i for i,m in enumerate(data['methods'])}
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.1),layout='constrained',sharey=True)
    for ax,xmax,labels in zip(axes,(13,2),(MAIN,['D2','D6','D6_CSI','D7','D8','D9'])):
        x=np.linspace(0,xmax,401)
        for m in labels:
            inside=(data['error_m'][keys[m]][:,:,None]<=x).mean(axis=(0,1))
            ax.plot(x,inside,label=m,color=COLORS[m],lw=1.5,ls='--' if m=='D6_CSI' else '-')
        ax.set(xlabel='Raw test position error (m)',ylabel='Mean cumulative fraction',ylim=(0,1.02))
        ax.grid(alpha=.22);ax.legend(loc='lower right',frameon=False,fontsize=8,ncol=2)
    axes[0].set_title('All absolute-coordinate methods')
    axes[1].set_title('Detail below 2 m')
    save(fig,out/'position_error_cdf.png')

    true=data['true_xy'];ap=data['ap_xy']
    combined=np.concatenate((true,ap))
    limits=np.column_stack((combined.min(axis=0)-.6,combined.max(axis=0)+.6))
    rgb=.15+.72*(true-true.min(0))/np.maximum(np.ptp(true,axis=0),1e-6)
    colors=np.column_stack((rgb,np.full(len(rgb),.38)))
    def chart(ax,xy,title):
        ax.scatter(*true.T,c='#242424',alpha=.15,s=2.8,lw=0)
        ax.scatter(*xy.T,c=colors,alpha=.68,s=3.4,lw=0)
        ax.scatter(*ap.T,c='#151515',marker='^',s=22)
        ax.set(xlim=limits[0],ylim=limits[1],aspect='equal',title=title,xlabel='x (m)',ylabel='y (m)')
    fig,axes=plt.subplots(2,3,figsize=(11.4,8.1),layout='constrained')
    for ax,m in zip(axes.ravel(),('P2','D2','D6','D7','D8','D9')):
        chart(ax,data['xy'][keys[m],0],f'{m} · seed 10')
    save(fig,out/'raw_charts_seed10.png')
    for m in ('D7','D8','D9'):
        fig,axes=plt.subplots(2,5,figsize=(16.4,6.9),layout='constrained')
        for ax,seed,xy in zip(axes.ravel(),data['seeds'],data['xy'][keys[m]]):
            chart(ax,xy,f'{m} · seed {seed}')
        save(fig,out/f'charts_{m}_all_seeds.png')

    losses=get(root/'loss_history.csv');grads=get(root/'weighted_gradients.csv')
    for mode,source,terms,filename in [
        ('Loss',losses,('total','triplet','bilateration','box','h'),'training_losses.png'),
        ('Weighted gradient norm',grads,('total','triplet','bilateration','box','h'),'weighted_gradients.png')]:
        fig,axs=plt.subplots(2,3,figsize=(12.3,6.5),layout='constrained')
        for ax,term in zip(axs.flat,terms):
            for m in ['P2',*JOIN]:
                sub=[r for r in source if r['method']==m and (mode=='Loss' or r['batch']=='1')]
                if not any(number(r[term])>0 for r in sub):
                    continue
                epochs=sorted({int(v['epoch']) for v in sub})
                z=np.array([[number(r[term]) for r in sub if int(r['epoch'])==ep] for ep in epochs])
                med=np.nanmean(z,axis=1);sd=np.nanstd(z,axis=1,ddof=1)
                ax.plot(epochs,med,color=COLORS[m],label=m,lw=1.4,marker='o' if mode!='Loss' else None,ms=3)
                ax.fill_between(epochs,np.maximum(med-sd,1e-9),med+sd,color=COLORS[m],alpha=.13)
            ax.set(xlabel='Epoch',ylabel=mode,yscale='log',title=term)
            ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=8)
        axs.ravel()[-1].set_axis_off()
        save(fig,out/filename)

    ap_rows=get(root/'ap_count_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),layout='constrained')
    for ax,key in zip(axes,('MDE','P95')):
        for m in JOIN:
            rr=[r for r in ap_rows if r['method']==m]
            ax.errorbar(range(5),[number(r[key+'_mean']) for r in rr],
                        yerr=[number(r[key+'_sd']) for r in rr],marker='o',color=COLORS[m],label=m,capsize=3)
        ax.set(xticks=range(5),xlabel='Qualified horizontal APs',ylabel=f'{key} (m)')
        ax.grid(alpha=.21);ax.legend(frameon=False)
    save(fig,out/'ap_count_position.png')


def report(root):
    ss={r['method']:r for r in get(root/'summary_scores.csv')}
    paired={(r['reference'],r['method']):r for r in get(root/'paired_summary.csv')}
    axis_rows=get(root/'ap_count_summary.csv')
    conflict=get(root/'gradient_conflict_summary.csv')
    grad=get(root/'weighted_gradients.csv')
    loss=get(root/'loss_history.csv')
    best=min(JOIN,key=lambda m:number(ss[m]['MDE_mean']))
    late={(r['method'],r['pair']):r for r in conflict if r['phase']=='late'}
    diagnostic={}
    for m in ('D8','D9'):
        last=[get(root/'formal'/m/f'seed{s}'/'loss.csv')[-1] for s in range(10,20)]
        diagnostic[m]={k:float(np.mean([number(r[k]) for r in last])) for k in ('bilateration','h')}
    per_seed={(r['method'],r['seed']):r for r in get(root/'per_seed_scores.csv')}
    lines=['# S5-C　原有几何损失与质量感知方向损失的联合消融','',
           f'在固定 stride5 测试协议下，D2 的 MDE 为 **{m_sd(ss["D2"],"MDE")} m**。'
           f'四个余弦组中，十种子平均 MDE 最低的是 **{best}（{m_sd(ss[best],"MDE")} m）**。'
           '下面的配对差和梯度快照用来判断各个原有几何损失的增益。','',
           '**D7 和 D9 的 MDE 在十个配对种子上都高于 D2。D8 与 D2 基本持平。** D7–D9 均无镜像或坍塌，D2 同样为零。'
           '在当前锁定权重下，原有几何项未给 D2 带来稳定的定位改善。','',
           '## 实验设置','',
           'D2 的 E2、M2 六对等权水平方向余弦、Q1 二值掩码、0.94 m 固定 UE 高度与方向权重 5 直接复用。'
           'Q1 要求水平平均 R_sub ≥ 0.90、R_pair ≥ 0.80、AP 中位 SNR ≥ 10。'
           '输入是原 416 维归一化幅度特征，输出仍是二维坐标。']
    table(lines,['组','时间三元组','双边定位','LoS 框','水平余弦项'],
          [('D2',1,0,0,5),('D7',1,1,0,5),('D8',1,0,1,5),('D9',1,1,1,5)])
    lines.extend(['目标函数为 $L=L_t+\\lambda_b L_{bi}+\\lambda_{box}L_{box}+5L_h$。D9 的三元组出现一次。'
                  '三元组按有效 anchor 平均，双边定位按有效近远 AP 对平均，框按最强合格 AP 分配后按有效 UE 记录平均，'
                  '水平余弦按合格记录–AP 观测权重总量平均。三项几何约束均限于同批去重的实际转发记录。'
                  '双边定位沿用未归一化复 CIR 的 `20 log10(L2)`、Pthr=15 dB、Mp=3 dB、Mb=0.5 m。'
                  '框参数沿用 `bb_src=ap、box_mode=1`，填充记录和空几何约束按原实现处理。',
                  '双边分量对 $[d_{near}-d_{far}+0.5]_+$ 求均值，框分量对预测位置到所选矩形的平方距离求均值，'
                  '水平项对预测方向与 AP 水平轴的点积和 CSI 方向余弦的平方差加权求均值。','',
                  '训练使用原 13,345 条、测试 3,336 条，Tc=5 s、Mt=0.5、100 anchors／批、134 步／轮。'
                  '100 轮末次模型，Adam 初始 0.001，每 25 轮乘 0.1。'
                  '30 个新模型使用 seed 10–19，复用 S5-B 的 PackedFit，梯度夹角只在原有日志快照中计算。'
                  '首批各项损失和梯度范数与 D2／P2 存档在相同种子下核对，所有轮次检验总损失权重恒等式。'
                  '同种子的首轮采样摘要和 NumPy 随机流末端索引也与存档一致。'
                  '本轮固定损失权重并复用同一测试集，属于原协议消融。','',
                  '[锁定配置](run01/locked_design.json) · [损失核验](run01/loss_parity.csv) · [训练入口](train_s5c.py)','',
                  '## 十种子正式结果','',
                  '绝对定位用网络原始输出。镜像根据预测和真值的中心化互协方差行列式符号诊断，未修改预测。'
                  '坍塌口径沿用 S5-B。B1 位于任意坐标系。B2 单列为存档参考，其旧结果依据训练集的 10 个真值点完成仿射校准，'
                  '不进入本轮原始绝对坐标配对。'])
    table(lines,['方法','MDE m','RMSE m','中位误差 m','P95 m','镜像／10','坍塌／10'],
          [[m,*[m_sd(ss[m],k) for k in ('MDE','RMSE','median_m','P95')],
            ss[m]['mirror_count'] or '—',ss[m]['collapse_count']] for m in ('B1',*MAIN)])
    table(lines,['方法','TW','CT','KS','RD','KNN@10'],
          [[m,*[m_sd(ss[m],k,4) for k in ('TW','CT','KS','RD','KNN10')]] for m in ('B1','B2',*MAIN)])
    lines.extend([f'B2 存档的校准结果为 MDE **{m_sd(ss["B2"],"MDE")} m**，P95 **{m_sd(ss["B2"],"P95")} m**。','',
                  '[正式汇总 CSV](run01/summary_scores.csv) · [逐种子指标](run01/per_seed_scores.csv) · '
                  '[镜像明细](run01/orientation_diagnostic.csv) · [定位 CDF](run01/figures/position_error_cdf.png)','',
                  '## 配对消融'])
    table(lines,['比较','MDE 差 m','P95 差 m','MDE 较低种子数'],
          [[f'{a} → {b}',f'{number(r["MDE_delta_mean"]):+.4f} ± {number(r["MDE_delta_sd"]):.4f}',
            f'{number(r["P95_delta_mean"]):+.4f} ± {number(r["P95_delta_sd"]):.4f}',f'{r["MDE_lower_seeds"]}/{r["MDE_paired_n"]}']
           for (a,b),r in paired.items()])
    lines.extend(['差为右组减左组。D7、D8、D9 都与 D2 使用同一个方向残差和权重，因此这些对照可直接读出相应 AP 几何项的影响。'
                  'D6 和 D9 都以 P2 为基础，D6 使用权重 2 的水平圆周相位残差，D9 使用权重 5 的水平余弦平方残差。'
                  '权重与残差的数值尺度不同，D6→D9 反映两套锁定配置的差异。',
                  f'同一 seed 10 上，P2 的直接 MDE 为 {number(per_seed["P2","10"]["MDE"]):.3f} m，'
                  f'D9 为 {number(per_seed["D9","10"]["MDE"]):.3f} m。十种子 P2→D9 的配对改善包含基线中的九个镜像种子。','',
                  '[不删种子的逐 seed 配对](run01/paired_by_seed.csv) · [配对汇总](run01/paired_summary.csv)','',
                  '### 按合格水平 AP 数量分组'])
    table(lines,['合格 AP','测试数','D2 MDE m','D7 MDE m','D8 MDE m','D9 MDE m'],
          [[n,*([next(r['records'] for r in axis_rows if r['method']=='D2' and int(r['qualified_ap_count'])==n)]),
            *[m_sd(next(r for r in axis_rows if r['method']==m and int(r['qualified_ap_count'])==n),'MDE') for m in JOIN]]
           for n in range(5)])
    lines.extend(['各组使用同一份 Q1 水平掩码。0 个合格 AP 仅表示该测试记录无有效水平观测用于分组，网络仍从幅度特征直接定位。','',
                  '[按 AP 数量全部指标](run01/ap_count_summary.csv) · [分组图](run01/figures/ap_count_position.png)','',
                  '## 损失与梯度'])
    table(lines,['方法','末轮三元组','末轮双边','末轮框','末轮余弦','第 100 轮首批加权梯度范数 T/B/Box/H'],
          [[m,*[f'{np.mean([number(r[k]) for r in loss if r["method"]==m and r["epoch"]=="100"]):.5f}'
                for k in ('triplet','bilateration','box','h')],
            ' / '.join(f'{np.mean([number(r[k]) for r in grad if r["method"]==m and r["epoch"]=="100" and r["batch"]=="1"]):.4g}'
                       for k in ('triplet','bilateration','box','h'))] for m in ['P2',*JOIN]])
    selected=[r for r in conflict if r['phase']=='late' and r['pair'].endswith('__h')]
    table(lines,['方法','梯度对','后期有效快照数','平均余弦','负余弦比例'],
          [[r['method'],r['pair'],r['valid'],f'{number(r["mean_cosine"]):+.3f}' if r['valid']!='0' else '—',
            f'{number(r["negative_fraction"]):.1%}' if r['valid']!='0' else '—'] for r in selected])
    lines.extend(['梯度记录首轮前三批和第 25、50、75、100 轮的首批。后期表汇总第 75、100 轮，最多 20 个快照。'
                  '负余弦表示该快照里的两个分项在参数空间有相反分量，零梯度属于无定义。'
                  '这可诊断局部优化冲突，结果以原始定位配对和分组表现为准。','',
                  f'在后期快照中，双边定位与水平余弦梯度的平均夹角余弦为 '
                  f'**{number(late["D7","bilateration__h"]["mean_cosine"]):+.3f}（D7）** 和 '
                  f'**{number(late["D9","bilateration__h"]["mean_cosine"]):+.3f}（D9）**。'
                  f'在同一框约束背景下，D8→D9 末轮的双边诊断分量从 '
                  f'**{diagnostic["D8"]["bilateration"]:.5f}** 降到 **{diagnostic["D9"]["bilateration"]:.5f}**，'
                  f'水平余弦残差从 **{diagnostic["D8"]["h"]:.5f}** 升到 **{diagnostic["D9"]["h"]:.5f}**。'
                  'D8 中双边分量的权重为零，原批量前向仍记录该诊断值。'
                  '结合 D7、D9 的配对退化，当前权重下优化双边排序与维持 CSI 方向一致性存在权衡。'
                  'D8 的框在模型落入矩形后为零，提供内区坐标信息有限。','',
                  '[损失曲线](run01/figures/training_losses.png) · [加权梯度图](run01/figures/weighted_gradients.png) · '
                  '[梯度快照 CSV](run01/weighted_gradients.csv) · [梯度角明细](run01/gradient_cosines.csv) · '
                  '[分阶段角度汇总](run01/gradient_conflict_summary.csv)','',
                  '## 图谱和交付','',
                  '[同 seed 原始图谱](run01/figures/raw_charts_seed10.png) · [D7 十种子](run01/figures/charts_D7_all_seeds.png) · '
                  '[D8 十种子](run01/figures/charts_D8_all_seeds.png) · [D9 十种子](run01/figures/charts_D9_all_seeds.png) · '
                  '[逐样本预测和误差](run01/predictions_and_errors.npz) · [验收结果](run01/verified.json)','',
                  '**S5-C 在本轮三组消融后停止。**'])
    Path('S5C_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def package(root):
    report=Path('S5C_REPORT.md')
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        assert Path(link).is_file(),link
    s=get(root/'summary_scores.csv')
    assert len(s)==10 and all(r['seed_count']=='10' for r in s)
    assert len(get(root/'paired_by_seed.csv'))==70 and len(get(root/'loss_parity.csv'))==30
    common=[report,Path('config.json'),*sorted(Path('.').glob('*.py')),
            *sorted(p for p in root.glob('*') if p.is_file()),*sorted((root/'figures').glob('*.png'))]
    full=common+sorted(p for p in (root/'formal').rglob('*') if p.is_file())
    target=Path('artifacts');target.mkdir(exist_ok=True)
    for suffix,files in [('summary',common),('full',full)]:
        path=target/f'DICHASUS_AoA_S5C_{suffix}.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in files:
                z.write(p,Path('S5C_geometry_ablation')/p,compress_type=zipfile.ZIP_STORED if p.suffix in ('.png','.npz') else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist())==len(files) and z.testzip() is None
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):
                digest.update(chunk)
        print(path,len(files),path.stat().st_size,digest.hexdigest(),flush=True)


if __name__=='__main__':
    import json
    root=Path(json.loads(Path('config.json').read_text())['output'])
    plots(root)
    report(root)
    package(root)
