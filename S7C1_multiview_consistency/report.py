"""Build the seven-view pilot results, budget audit and comparison figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from train import root,labels,seeds,cfg,BASE,csv_write,csv_rows,read_json,read_npz,write_json

names=['实测','20 dB','15 dB','10 dB','5 dB','0 dB','AP 独立']
ticks=['Measured','20','15','10','5','0','AP mix']
methods=['C0','C1','C2','C3']
palette=['#667487','#2a609c','#b26922','#12735c']


def save(fig,name):
    for ax in fig.axes:
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.14)
    fig.savefig(root/name,dpi=156,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def avg(rows,k):
    return np.mean([float(v[k]) for v in rows])


def macro(raw):
    result=[]
    for m in methods:
        for group,views in [('all',labels),('augmented',labels[1:]),('low',labels[4:6])]:
            for z in seeds:
                rows=[r for r in raw if r['method']==m and r['level'] in views and int(r['seed'])==z]
                assert len(rows)==len(views)
                result.append(dict(method=m,group=group,seed=z,**{k:avg(rows,k) for k in ('MDE','P95','mean_shift','TW','CT','KS','RD')}))
    csv_write(root/'macro_per_seed.csv',result)
    macro_rows=[]
    for m in methods:
        for group in ('all','augmented','low'):
            runs=[r for r in result if r['method']==m and r['group']==group]
            out=dict(method=m,group=group)
            for k in ('MDE','P95','mean_shift','TW','CT','KS','RD'):
                out[k+'_mean']=avg(runs,k)
                out[k+'_sd']=float(np.std([x[k] for x in runs],ddof=1))
            macro_rows.append(out)
    csv_write(root/'macro_summary.csv',macro_rows)
    return macro_rows


def graphics(root,by,detail):
    fig,axs=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    for a,k,title in zip(axs.flat,['MDE','P95','mean_shift','shift_P95'],
                          ['Direct MDE','Direct P95','Mean displacement from measured view','P95 displacement from measured view']):
        for m,color in zip(methods,palette):
            v=np.array([float(by[m,l][k+'_mean']) for l in labels])
            s=np.array([float(by[m,l][k+'_sd']) for l in labels])
            a.plot(range(7),v,'o-',color=color,lw=1.65,ms=4,label=m)
            a.fill_between(range(7),np.maximum(0,v-s),v+s,color=color,alpha=.12)
        a.set(title=title,xticks=range(7),xticklabels=ticks,ylabel='Metres')
        a.tick_params(labelsize=8)
    axs[0,0].legend(ncol=4,fontsize=8)
    fig.suptitle('Same test records, independent added noise · mean ± seed SD')
    save(fig,'location_and_shift.png')
    fig,axs=plt.subplots(1,3,figsize=(13.4,4.2),layout='constrained')
    for axis,key,title in zip(axs,['MDE','P95','mean_shift'],['MDE','P95','Mean position shift']):
        axis.axhline(0,c='#33404e',lw=1)
        for j,level in enumerate(labels):
            delta=[float(detail['C3',level,z][key])-float(detail['C1',level,z][key]) for z in seeds]
            axis.scatter(j+np.array([-.11,0,.11]),100*np.array(delta),c='#237e76',s=22)
            axis.scatter(j,100*np.mean(delta),marker='_',s=220,c='#192d3a')
        axis.set(xticks=range(7),xticklabels=ticks,ylabel='C3 minus C1 (cm)',title=title)
        axis.tick_params(axis='x',labelrotation=27,labelsize=8)
    fig.suptitle('Paired seed effects · bars show the mean · negative favors C3')
    save(fig,'paired_c3_c1.png')
    logs=csv_rows(root/'epoch_losses.csv')
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.1),layout='constrained')
    for a,k,title in zip(axs.flat,['total','triplet','horizontal','weighted_consistency'],
                          ['Total objective','Temporal triplet','Horizontal geometry (unweighted)','Weighted consistency']):
        for m,color in zip(methods,palette):
            if k=='weighted_consistency' and m in ('C0','C1'):
                continue
            v=np.array([[float(r[k]) for r in logs if r['method']==m and int(r['seed'])==z] for z in seeds])
            assert v.shape==(3,100)
            avg=v.mean(axis=0)
            sd=v.std(axis=0,ddof=1)
            a.plot(np.arange(1,101),avg,c=color,lw=1.55,label=m)
            a.fill_between(np.arange(1,101),np.maximum(0,avg-sd),avg+sd,color=color,alpha=.13)
        a.axvspan(0,10,alpha=.08,color='#a27836')
        a.set(xlim=(1,100),xlabel='Epoch',title=title)
        a.legend(fontsize=8,ncol=2)
    save(fig,'training_curves.png')
    ids=read_npz(root/'split_indices.npz')['test']
    gt=np.load(Path(read_json(BASE/'config.json')['data_dir'])/'UE_pos.npy')[ids,:2]
    for level,tag in [('measured','Measured'),('snr0','0 dB'),('independent_ap','Independent AP noise')]:
        fig,axs=plt.subplots(4,3,figsize=(11.5,12),sharex=True,sharey=True,layout='constrained')
        for i,m in enumerate(methods):
            for j,z in enumerate(seeds):
                a=axs[i,j]
                p=read_npz(next(r['chart'] for r in csv_rows(root/'formal_final.csv') if r['method']==m and int(r['seed'])==z))
                xy=p['xy'][labels.index(level)]
                a.scatter(*gt.T,c='#757b82',s=1.1,linewidths=0,alpha=.3)
                a.scatter(*xy.T,c=palette[i],s=1.4,linewidths=0,alpha=.62)
                a.set_aspect('equal',adjustable='box')
                a.set_title(f"{m}   ·   seed {z}   ·   {float(detail[m,level,z]['MDE']):.3f} m",fontsize=10)
        fig.suptitle(f'{tag} · raw chart in metres · gray = ground truth')
        save(fig,f'charts_{level}.png')


def report():
    locked=read_json(root/'selection.json')
    assert not locked['test_used']
    raw=csv_rows(root/'per_seed_metrics.csv')
    by={(r['method'],r['level']):r for r in csv_rows(root/'summary.csv')}
    detail={(r['method'],r['level'],int(r['seed'])):r for r in raw}
    assert len(by)==28 and len(detail)==84
    mlist=macro(raw)
    macro_by={(r['method'],r['group']):r for r in mlist}
    def stat(m,name,k):
        return float(by[m,name][k+'_mean'])
    def diff(m,b,k,l):
        return stat(m,l,k)-stat(b,l,k)
    def delta(k,g):
        return macro_by['C3',g][k+'_mean']-macro_by['C1',g][k+'_mean']
    budget=csv_rows(root/'compute.csv')
    seconds={m:avg([r for r in budget if r['method']==m],'packed_3_seed_training_s') for m in methods}
    table=[]
    for level in labels:
        p=[v for v in csv_rows(root/'paired_summary.csv') if v['level']==level and v['method']=='C3' and v['baseline']=='C1'][0]
        table.append([names[labels.index(level)],f"{stat('C1',level,'MDE'):.4f}",f"{stat('C3',level,'MDE'):.4f}",
                      f"{1000*diff('C3','C1','MDE',level):+.1f}",f"{1000*diff('C3','C1','P95',level):+.1f}",
                      f"{1000*diff('C3','C1','mean_shift',level):+.1f}",p['MDE_wins']+'/3'])
    lines=['# S7-C1 多视图 CSI 位置一致性','',
           '## 一致性损失相对普通增强的额外作用','',
           f"验证集锁定 C2 和 C3 的位置一致性权重分别为 {locked['weights']['C2']} 和 {locked['weights']['C3']}。"
           f"四组各使用三个配对种子。C3 相对 C1，七条件平均 MDE 变化为 {1000*delta('MDE','all'):+.1f} mm，"
           f"六个加噪视图平均位置偏移变化为 {1000*delta('mean_shift','augmented'):+.1f} mm。"
           f"5 和 0 dB 等权平均 MDE 变化为 {1000*delta('MDE','low'):+.1f} mm，P95 变化为 {1000*delta('P95','low'):+.1f} mm。"
           '差值定义为 C3 减 C1，负值表示降低。','',
           '| 条件 | C1 MDE (m) | C3 MDE (m) | ΔMDE (mm) | ΔP95 (mm) | Δ平均偏移 (mm) | 改善种子 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines+=['| '+' | '.join(row)+' |' for row in table]
    lines+=['','![逐种子配对对照](paired_c3_c1.png)','',
            '## 视图与训练约束','',
            '采用 S6-C 的原始复数 CSI 和 Local 预处理。在原始频域观测上为各 AP 新增独立复高斯噪声，再完成 AP 内校准、公共时延处理和 13 抽头 CIR 提取。'
            '标称 dB 由 128 个带内频点的 AP 平均接收功率除以注入噪声期望功率得到。实测原噪声仍在。AP 独立条件由每条记录、每个 AP 分别等概率抽取五个加噪档。','',
            '用采集文件和原始索引唯一标识 16,681 条源记录，逐项核对时间戳。训练、验证、测试按源划分为 10,676、2,669、3,336 条，同一记录的全部视图共享划分。'
            '训练每档有两份固定噪声实现，逐记录逐轮轮换。验证和测试分别使用独立的噪声流，AP 独立组再使用独立随机流。'
            '每档的测试加噪视图对所有方法和种子固定，跨种子 SD 反映训练波动。','',
            '网络继续使用 D2 的 416 维输入和二维原始输出。时序三元组权重 1，水平余弦方向损失权重 5，M2 六对等权估计配 S7-B2 Uniform。'
            '筛选和方向目标均从对应监督视图产生。UE 真实坐标只在验证和最终评价时计算指标。','',
            '| 组别 | 三元组与方向监督 | 一致性 | 每个源样本每次参与的前向视图数 |',
            '| --- | --- | --- | ---: |',
            '| C0 | 实测 | 无 | 1 |','| C1 | 混合增强 | 无 | 1 |',
            '| C2 | 实测 | 实测预测指导加噪预测 | 2 |','| C3 | 与 C1 相同的混合增强 | 实测预测指导加噪预测 | 2 |','',
            '同一网络作用于两个视图，按批内去重后的实际源样本取均值。'
            '一致性项为 `mean(||f(H_noise) − stop_gradient(f(H_clean))||²)`。实测分支仍能通过原损失接收梯度。'
            '第 1–10 轮一致性系数为零，第 11–20 轮线性增至目标值。C1 与 C3 的主监督均在实测和 20、15、10、5、0 dB 共六档中均衡轮换。'
            '同源样本在同一轮复用相同视图。每份时间三元组只计一次主损失。','',
            '验证扫描采用 seed 10–12，按七条件和三种子等权平均 MDE 选取每组权重，P95 用于打破并列。锁定后在原完整 13,345 条训练记录上拟合，保留原测试集。'
            '只评价未对齐的绝对输出。C0 复用 S7-B2 同模型实测 Uniform 权重，重推坐标并核验采样摘要和实测指标。','',
            '| 组别 | 权重 | 验证 MDE (m) | 验证 P95 (m) | 平均视图偏移 (m) |',
            '| --- | ---: | ---: | ---: | ---: |']
    for r in csv_rows(root/'validation_grid.csv'):
        lines.append('| '+' | '.join([r['method'],r['weight']]+[f"{float(r[k]):.4f}" for k in ('MDE','P95','bias')])+' |')
    lines+=['','## 定位指标与图谱结构','',
            'MDE 与 P95 先在每个种子的测试记录上计算，再报告三种子均值与样本标准差。偏移为同一模型对同一记录加噪与实测视图的二维预测距离。'
            'TW、CT、KS、RD 和镜像判定沿用 S6-C。按视图分别评价，图谱指标的标准差和原始配对结果在 CSV 中。','',
            '| 测试 | 组别 | MDE ± SD (m) | P95 ± SD (m) | 平均偏移 / 偏移 P95 (m) | TW | CT | KS | RD | 镜像 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for j,l in enumerate(labels):
        for m in methods:
            row=by[m,l]
            cells=[names[j],m]
            for k in ['MDE','P95']:
                cells.append(f"{float(row[k+'_mean']):.4f} ± {float(row[k+'_sd']):.4f}")
            cells.append(f"{stat(m,l,'mean_shift'):.4f} / {stat(m,l,'shift_P95'):.4f}")
            cells.extend(f'{stat(m,l,k):.4f}' for k in ('TW','CT','KS','RD'))
            cells.append(row['mirrors']+'/3')
            lines.append('| '+' | '.join(cells)+' |')
    lines+=['','![误差和偏移](position_and_shift.png)','',
            '## 训练预算与开销','',
            '每个模型均为 100 轮，每种子正式训练 13,400 次 Adam 更新。下表的次数对三个种子取平均，耗时为同时训练三种子的实际计时，'
            'C0 记录来自历史日志。两个视图分支共享同一组参数且一次性更新。验证扫描和特征构建单列，训练时间不包含指标计算。','',
            '| 组别 | 三元组数 | 去重源样本累计出现次数 | 前向视图数 | 三种子耗时 (s) | 相对 C1 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m in methods:
        a=[r for r in budget if r['method']==m]
        cells=[f"{avg(a,k):,.0f}" for k in ('triplets','unique_source_occurrences','forward_views')]
        lines.append(f"| {m} | "+' | '.join(cells)+f" | {seconds[m]:.1f} | {seconds[m]/seconds['C1']:.2f}× |")
    lines+=['',f"CSI 构建耗时 {read_json(root/'inputs/complete.json')['seconds']:.1f} s。"
            "训练特征使用预先计算的有限噪声视图，推理仅用单个待测输入。扫描与正式训练各自复用同种子采样序列。",'',
            '![收敛曲线](convergence.png)','',
            '## 结果文件','',
            '[逐种子指标](per_seed_metrics.csv) · [七档汇总](summary.csv) · [配对差值](paired_deltas.csv) · '
            '[验证权重](validation_grid.csv) · [训练曲线数据](epoch_losses.csv) · [计算预算](compute.csv) · [方向覆盖率](view_coverage.csv)','',
            '[实测、0 dB、AP 独立坐标图](charts.png) · [七条件样本误差](sample_errors.npz) · [各档偏移分量](summary.csv)','']
    (root/'S7C1_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def figures(by,detail,ids,truth):
    fig,axs=plt.subplots(2,2,figsize=(11.6,6.6),layout='constrained')
    for ax,k,title in zip(axs.flat,('MDE','P95','mean_shift','shift_P95'),('Mean localization error','95th percentile error',
                         'Mean displacement from measured','P95 displacement from measured')):
        for m,color in zip(methods,palette):
            mu=np.array([stat(m,l,k) for l in labels])
            sd=np.array([float(by[m,l][k+'_sd']) for l in labels])
            ax.plot(mu,'o-',lw=1.7,color=color,label=m)
            ax.fill_between(np.arange(7),np.maximum(mu-sd,0),mu+sd,color=color,alpha=.10)
        ax.set(xticks=range(7),xticklabels=ticks,title=title,ylabel='m')
        ax.tick_params(axis='x',labelsize=8)
    axs[0,0].legend(ncol=2,fontsize=8)
    save(fig,'position_and_shift.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
    for a,k,title in zip(axes,('MDE','P95','mean_shift'),('MDE','P95','Mean position shift')):
        a.axhline(0,color='#1d2e37',lw=1)
        for j,l in enumerate(labels):
            x=np.array([float(detail['C3',l,z][k])-float(detail['C1',l,z][k]) for z in seeds])
            a.scatter(j+np.array([-.1,0,.1]),x*100,c=palette[-1],s=28)
            a.scatter(j,x.mean()*100,c='#1d2e37',marker='_',s=258,zorder=5)
        a.set(xticks=range(7),xticklabels=ticks,title=title,ylabel='Paired change (cm)')
        a.tick_params(axis='x',labelrotation=29,labelsize=8)
    fig.suptitle('C3 minus C1 · negative favors consistency · bars show means')
    save(fig,'paired_c3_c1.png')
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),layout='constrained')
    losses=csv_rows(root/'epoch_losses.csv')
    for ax,k,desc in zip(axes.flat,['total','triplet','horizontal','weighted_consistency'],
                        ['Total objective','Temporal triplet','Horizontal geometry','Weighted position consistency']):
        for m,c in zip(methods,palette):
            if m in ('C0','C1') and k=='weighted_consistency':continue
            vals=np.array([[float(r[k]) for r in losses if r['method']==m and int(r['seed'])==s] for s in seeds])
            assert vals.shape==(3,100)
            mu,sd=vals.mean(axis=0),vals.std(axis=0,ddof=1)
            ax.plot(np.arange(1,101),mu,lw=1.5,c=c,label=m)
            ax.fill_between(np.arange(1,101),np.maximum(0,mu-sd),mu+sd,color=c,alpha=.1)
        ax.set(title=desc,xlabel='Epoch',xlim=(1,100))
        ax.axvspan(1,10,alpha=.07,color='#c37119')
        ax.legend(fontsize=8,ncol=2)
    save(fig,'convergence.png')
    fig,axes=plt.subplots(4,3,figsize=(11,12),layout='constrained',sharex=True,sharey=True)
    data=read_npz(root/'sample_errors.npz')
    charts=data['xy']
    lo=np.minimum(truth.min(axis=0),charts.min(axis=(0,1,2,3)))-.6
    hi=np.maximum(truth.max(axis=0),charts.max(axis=(0,1,2,3)))+.6
    for i,(m,c) in enumerate(zip(methods,palette)):
        for a,j in zip(axes[i],[0,5,6]):
            a.scatter(*truth.T,s=1,color='#818b96',alpha=.33,lw=0)
            a.scatter(*charts[i,0,j].T,s=1,color=c,alpha=.7,lw=0)
            a.set(aspect='equal',xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=f'{m} · {ticks[j]}')
    fig.suptitle('Seed 10 · direct coordinates (m) · gray = reference')
    save(fig,'charts.png')


if __name__=='__main__':
    assert not read_json(root/'evaluated.json')['selection']['test_used']
    summary=csv_rows(root/'summary.csv')
    raw=csv_rows(root/'per_seed_metrics.csv')
    by={(r['method'],r['level']):r for r in summary}
    detail={(r['method'],r['level'],int(r['seed'])):r for r in raw}
    assert len(by)==28 and len(detail)==84
    stat=lambda m,l,k:float(by[m,l][k+'_mean'])
    ids=read_npz(root/'split_indices.npz')['test']
    truth=np.load(Path(read_json(BASE/'config.json')['data_dir'])/'UE_pos.npy')[ids,:2].astype(np.float32)
    xy=np.stack([[read_npz(v['chart'])['xy'] for v in sorted([r for r in csv_rows(root/'formal_final.csv') if r['method']==m],
                 key=lambda r:int(r['seed']))] for m in methods])
    for i,m in enumerate(methods):
        for t,s in enumerate(seeds):
            for j,l in enumerate(labels):
                e=np.linalg.norm(xy[i,t,j]-truth,axis=-1)
                np.testing.assert_allclose([e.mean(),np.percentile(e,95)],
                            [float(detail[m,l,s][k]) for k in ('MDE','P95')],atol=1.e-6)
    np.savez_compressed(root/'sample_errors.npz',xy=xy,truth=truth,index=ids,methods=methods,levels=labels,seeds=seeds,
                        position_error=np.linalg.norm(xy-truth,axis=-1),
                        shift=np.linalg.norm(xy-xy[:,:,:1],axis=-1))
    d=read_npz(root/'inputs/paired.npz')
    counts=[]
    for name in ('train','validation','original_train','test'):
        ix=d[name]
        for j,label in enumerate(labels[:-1]):
            active=d['w'][j,ix]
            counts.append(dict(split=name,level=label,records=len(ix),AP_coverage=float(active.mean()),
                               ge1=float(np.mean(active.sum(1)>=1)),ge2=float(np.mean(active.sum(1)>=2))))
    csv_write(root/'view_coverage.csv',counts)
    report()
    figures(by,detail,ids,truth)
    print('Audited 84 predictions, all views and coordinate shifts',flush=True)
