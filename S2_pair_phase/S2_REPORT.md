# S2 相邻阵元相位差空间分析

S2 在 cf02–cf04 的 **83,403 条原始记录**上计算了四个 AP 各六对水平阵元的相位差。与 E0 相比，E2 将单阵元对的子载波一致性中位数从 **0.826 提升到 0.949**，四个 AP 的不同阵元对也更一致。真实空间距离小于 0.1 m 时，E2 的平均绝对圆周相位变化仍为 **31.41°**。只看时间差超过 5 秒的近距回访时，该值升至 **43.06°**。

## 数据与实验条件

继承 S1 的 cf02、cf03、cf04 读取、官方物理通道映射与可追溯索引。每组包含同样的 18,602、22,643、42,158 条记录，共 **2,001,672 个记录–AP–阵元对观测**。P1–P3 为第一行三个从左到右的相邻对，P4–P6 为第二行三个从左到右的相邻对。UE 的原始三维真值用于作空间图和距离分箱，全部相位与 R 直接由复数 CSI 和固定校准计算。 [DICHASUS cf0x 数据说明](https://dichasus.github.io/datasets/data/dichasus-cf0x/)

| 组别 | 预处理 |
|---|---|
| E0 | 原始 CFR 的实部和虚部组成复数，物理通道重排并对频点做 FFT 移位。 |
| E1 | E0 加现有复现流程中的公共 STO 补偿。使用完整 1024 个移位频点、32 个原始通道估计共同相位斜率。 |
| E2 | E0 加该采集文件的官方逐通道 CPO/STO。使用 FFT 移位后的索引 `k`，乘 `exp(j × (CPO + 2π × STO × k / 1024))`。 |

E1 和 E2 均以 E0 为输入，校准各应用一次。E1 的公共因子对同一记录的两个通道相同，因子在同频点的共轭乘积中相消。实际计算所得 E1 对 E0 的最大绝对圆周差为 **0.000191°**，R 最大差为 **5.96×10⁻⁸**，符合浮点精度。 [官方 rev2 公共 STO 说明](https://dichasus.github.io/tutorials/tutorial/rev2-datasets/) · [REFTX 阵元级校准](https://dichasus.github.io/tutorials/tutorial/calibration/)

采用固定对称频带 `[-64, -1] ∪ [1, 64]`，即 DC 两侧各 64 个频点，主动避开 DC。有效条件为两路原始复数值及各组共轭乘积均有限且非零。三组共用同一个记录–阵元对–频点掩码。完整扫描中 128 个候选频点全部有效，无缺失观测。这里的有效性是数值检查，R 也按实测频点逐一计算。

对每个有效频点，计算 `C[k] = H2[k] × conj(H1[k])`，再对单位相量 `C[k] / |C[k]|` 做等权圆均值。均值的辐角是聚合相位 `φ`，模长为 `R`。S2 的 R 只衡量**同一阵元对跨子载波**的一致性。阵元对之间的相互一致性另用相位差的圆周距离统计。

## 相位分布和同一 AP 内的阵元对一致性

| AP | E0 R 中位数 | E2 R 中位数 | E0 阵元对间平均绝对圆周差 | E2 阵元对间平均绝对圆周差 |
|---|---:|---:|---:|---:|
| A | 0.770 | 0.949 | 90.89° | 56.24° |
| B | 0.854 | 0.958 | 92.39° | 63.97° |
| C | 0.815 | 0.892 | 94.63° | 53.85° |
| D | 0.881 | 0.961 | 91.81° | 58.58° |

表中的最后两列先对同一条记录、同一 AP 的各组阵元对计算 `|wrap(φ_i−φ_j)|`，再对六对组成的 15 种组合汇总。E2 降低了四个 AP 的差异，但仍留下约 **54–64°** 的 AP 内平均差。`pair_agreement.csv` 还保存每种组合的圆周平均偏移，以及偏移的合成向量模长。

各组的整体 R 四分位数分别为 E0/E1 **0.628、0.826、0.936**，E2 **0.799、0.949、0.982**。`R ≥ 0.8` 的观测占比由 **54.34%** 提升到 **74.95%**。这个比例只用于描述数据，以下时间和空间统计均保留所有有效的 R 值。E2 相对 E0 的单观测绝对圆周相位偏移中位数按 A、B、C、D 分别为 **92.22°、67.08°、78.36°、107.75°**。

- cf02 的三组、六对空间相位图可分 AP 查看。[AP A](run01/spatial_cf02_ap_A.png) · [AP B](run01/spatial_cf02_ap_B.png) · [AP C](run01/spatial_cf02_ap_C.png) · [AP D](run01/spatial_cf02_ap_D.png)
- [cf02–cf04 的 E2 空间相位总览](run01/spatial_e2_three_recordings.png) · [校准前后相位配对图](run01/calibration_before_after.png) · [六阵元对一致性矩阵](run01/six_pair_agreement.png) · [子载波 R 分布](run01/subcarrier_coherence_r.png)

空间图按固定规则每九条取一条显示，使用周期性色图。所有统计使用全量记录。

## 局部时间变化

时间图展示 cf02 文件起点后 **300–335 s** 的各 AP 第一水平对。每个圆点是一次原始观测，线段在 ±π 环绕和大于 0.1 s 的间隔处断开。全量时间统计使用同一文件内、间隔不超过 0.1 s 的相邻记录，共 **83,057 对**。E0/E1 的平均绝对圆周变化为 **9.99°**，E2 为 **9.58°**。E2 在 cf02、cf03、cf04 的值分别为 **9.50°、11.66°、8.51°**。全过程保留逐记录测量，没有沿时间或轨迹做平滑。

![cf02 相邻阵元相位时间图](run01/phase_time_traces.png)

## 空间距离与圆周相位变化

使用 UE 真值的三维欧氏距离，对每个文件内 `i < j` 且距离不超过 1 m 的记录对做精确分箱。每个记录对在**同一 AP、同一阵元对、同一组**下计算 `|wrap(φ_i−φ_j)|`。下表汇总三文件的 52,858,283 个 UE 记录对，并额外列出 `Δt > 5 s` 的 45,673,611 个回访对。前三档为左闭右开，最后一档包含 1 m。E1 与 E0 在表格精度下一致。分文件数据可在 CSV 中检查，cf04 在汇总中占有较大权重。

| 距离 (m) | 全部 UE 对数 | E0/E1 | E2 | 回访 UE 对数 | 回访 E0/E1 | 回访 E2 |
|---|---:|---:|---:|---:|---:|---:|
| 0–0.10 | 1,595,144 | 32.25° | 31.41° | 479,448 | 43.56° | 43.06° |
| 0.10–0.25 | 3,070,252 | 49.59° | 48.54° | 1,921,711 | 51.95° | 51.07° |
| 0.25–0.50 | 10,220,052 | 53.88° | 52.98° | 8,304,004 | 54.72° | 53.91° |
| 0.50–1.00 | 37,972,835 | 57.10° | 56.22° | 34,968,448 | 57.41° | 56.56° |

![空间距离与相位变化](run01/distance_phase_change.png)

相位变化随距离分档增大。最短距离档在回访子集上的误差明显高于全部近邻。E2 对每个距离档的改善约 **0.8–1.1°**，小于它对阵元对之间一致性的改善。同一文件和同一阵元对的固定 CPO 会同时移动两条记录的相位，在两条记录作差时相消。随频点变化的 STO 项仍能影响聚合相位。近距回访结果为后续使用多 AP 或置信度筛选提供了观测依据。

## 可复跑产物

- [phase_observations.npz](run01/phase_observations.npz) 保存 `phase_rad` 和 `coherence_r`，形状均为 `[83403, 3, 4, 6]`。同时保存每对有效频点数、文件编号、原始索引、时间戳、UE 坐标和 S1 的 `stride5_index`。
- [距离分箱](run01/distance_statistics.csv) · [R 统计](run01/coherence_statistics.csv) · [阵元对一致性](run01/pair_agreement.csv) · [校准相位偏移](run01/calibration_shift.csv) · [时间变化](run01/time_stability.csv) · [有效频点与输入核查](run01/extraction.json)
- 用三文件首条记录另行按通道校准公式验证 E0/E2 的 24 个阵元对。用 cf02 的固定子集穷举所有样本对，复核 KD-tree 在每档、每组、每对及两种时间分层上的计数和圆周变化。

服务器目录为 `/home/dianci/projects/channel_charting/DICHASUS_AoA/S2_pair_phase`，与 S1 同级。复跑使用独立输出目录 `rerun01`，继续复用 S1 的读取器和物理排列。

```bash
cd /home/dianci/projects/channel_charting/DICHASUS_AoA/S2_pair_phase
env CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/dianci/miniconda3/envs/channelcharting-preprocess/bin/python -B -u \
  extract_s2.py --config config.json --out rerun01

py=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
env OPENBLAS_NUM_THREADS=2 "$py" -B -u stats_s2.py --config config.json rerun01
env MPLBACKEND=Agg "$py" -B -u plot_s2.py --config config.json rerun01
```

**S2 已完成，停在本阶段等待人工确认。**
