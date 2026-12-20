# DICHASUS cf02 阵元相位差与 AoA 验证

第一阶段以 cf02 为试验数据。官方 REFTX 校准后，四个 AP 的 CSI 在同一组样本上的相位误差都下降，横向到达角投影的总体 MAE 从 **33.71°** 降到 **11.48°**。以预设的一致性阈值 `R ≥ 0.80` 筛选校准后的 CFR，保留了 **28.76%** 的 AP–样本观测，MAE 为 **3.42°**，P95 为 **9.27°**。每条记录只选一致性最高的合格 AP 时，可以覆盖 **1,524 / 2,067 条记录（73.73%）**，对应 MAE 为 **3.38°**，P95 为 **9.15°**。

## 数据和实验范围

- cf02 rev2 原始 TFRecords 一共扫描了 18,602 条记录。按文件内零基原始索引 `0, 9, 18, …` 选出 2,067 条，覆盖约 940.8 秒。每条记录有 `32 × 1024` 个复数频域 CSI 值，四个 AP 各有一个 `2 × 4` 阵列。载频 1.272 GHz，水平阵元间距 0.118 m，约为波长的 `0.50067` 倍。 [DICHASUS cf0x 说明](https://dichasus.github.io/datasets/data/dichasus-cf0x/) · [DaRUS 数据版本](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2854&version=3.0)
- AoA 估计函数接收复数 CSI、阵元映射、载频、间距和发布方校准常量。UE 的 `pos-tachy` 仅用于建立理论方向、误差和空间分布图。对齐 B1/P2 使用精确时间戳和已有测试索引。全流程使用确定性信号处理。
- 每个 AP 单独估计阵列右向轴上的方向余弦，表中角度为其反正弦。此定义保留左右符号，适于检验横向相位梯度。单一横向分量具有前后模糊，也保留了仰角投影的影响。cf02 本轮四个 AP 的 8,268 个几何参考均在对应阵列的前半空间。

## 估计与评价方法

`spec.json` 提供前视图的阵元映射、AP 中心和右向单位向量。每个 AP 有两行各三个相邻水平对。对每个阵元对计算 `conj(H_left) × H_right`，将有效结果归一为单位相量后做圆均值。圆均值的相位为 `Δφ`，模长 `R` 用于描述相邻对和所用频点的相位一致性。角度估计为 `asin(clip(Δφ/(2πd/λ), -1, 1))`。真实方向以 AP 到 UE 的三维单位向量在阵列右向轴上的投影为参考。理论相位按相同间距和载频计算，误差按 360° 折回后计算绝对值。配置的固定相位符号通过了正负角度注入与公共相位变化的合成检查。 [REFTX 校准与 AoA 教程](https://dichasus.github.io/tutorials/tutorial/calibration/)

| 方法 | 固定处理规则 |
|---|---|
| 未校准 CFR | FFT 移位后的 `[448,576)` 共 128 个频点，用原始复数 CSI 计算相邻阵元的相位差。 |
| REFTX 校准 CFR | 频点和估计器与未校准 CFR 相同，加入 cf02 官方逐通道 CPO/STO 校准 `exp(j × (cpo + 2π × sto × k/1024))`。 |
| REFTX 校准后最强抽头 | 校准并按 rev2 说明移除公共 STO，对复数 CSI 做 IFFT。在固定 `[507,520)` 窗内按 AP 八阵元合计能量选一个共同抽头，再计算相邻相位差。 |

`R ≥ 0.80` 是本阶段预设的描述性筛选。最强抽头法使用单个抽头上的六对阵元，CFR 法还跨 128 个频点聚合，同一阈值下两者的覆盖率和误差需要分别解释。官方校准值直接取自发布方文件，本轮没有用评估轨迹重新拟合偏移。 [rev2 公共 STO 说明](https://dichasus.github.io/tutorials/tutorial/rev2-datasets/)

## 结果

### 全部 8,268 个 AP–样本观测

| 方法 | 相位圆误差 MAE | 角度 MAE | 角度绝对误差中位数 | 角度 P95 | 误差 ≤10° |
|---|---:|---:|---:|---:|---:|
| 未校准 CFR | 77.91° | 33.71° | 26.99° | 88.94° | 15.55% |
| REFTX 校准 CFR | 28.64° | 11.48° | 4.84° | 49.22° | 72.81% |
| REFTX 校准后最强抽头 | 24.67° | 11.14° | 3.93° | 62.68° | 78.13% |

始终估计为阵列法线方向 `0°` 的参照 MAE 为 **20.56°**。校准 CFR 在四段等记录数区间的总体 MAE 为 **12.86°、11.10°、9.81°、12.17°**，说明收益覆盖了 cf02 的多个位置和时段。每个 AP 的结果如下。

| AP | 未校准 CFR MAE | 校准 CFR MAE / P95 | 最强抽头 MAE / P95 | 校准 CFR 高一致性覆盖 / MAE / P95 |
|---|---:|---:|---:|---:|
| A | 23.64° | 10.07° / 38.22° | 8.65° / 34.93° | 25.83% / 3.53° / 8.37° |
| B | 24.99° | 12.85° / 58.18° | 12.01° / 59.69° | 23.56% / 4.13° / 10.72° |
| C | 46.19° | 16.49° / 80.23° | 18.62° / 96.86° | 38.32% / 2.61° / 6.68° |
| D | 40.03° | 6.53° / 25.34° | 5.30° / 24.51° | 27.33% / 3.84° / 10.16° |

### 一致性筛选的样本覆盖

每条原始记录中，从 `R ≥ 0.80` 的 AP 选 `R` 最大的一个，误差评价随后进行。

| 方法 | 至少 1 个合格 AP | 至少 2 个合格 AP | 入选 AP 角度 MAE | 入选 AP 角度 P95 |
|---|---:|---:|---:|---:|
| 未校准 CFR | 0 | 0 | — | — |
| REFTX 校准 CFR | 1,524 / 2,067 | 692 / 2,067 | 3.38° | 9.15° |
| REFTX 校准后最强抽头 | 1,951 / 2,067 | 1,586 / 2,067 | 5.38° | 21.23° |

cf02 的校准 CFR 提供了可用于几何约束的方向信号。误差长尾和 AP 间差异仍然明显。最强抽头扩大了观测覆盖，也提高了总体 P95，尤其是 AP C。强且相位一致的抽头也可能来自反射，因此不能用主峰或 `R` 直接认定 LoS。本阶段结果覆盖一条轨迹，`R=0.80` 的覆盖率与误差尚需在 cf03、cf04 上验证。

## 图表与样本索引

![相邻阵元实测相位差与几何参考](run01/phase_comparison.png)

![三种估计的横向到达角投影与几何参考](run01/angle_comparison.png)

![各 AP 的角度误差空间分布](run01/spatial_error.png)

- [samples.csv](run01/samples.csv) 保留文件编号、零基原始索引、秒级原始时间戳、评估坐标、`stride5_index` 和 B1/P2 种子 10 的划分。精确时间戳对齐 414 条，其中测试集 97 条。对齐使用的 B1、P2 测试索引相同。本轮原始 cf02 时间戳无重复，1,653 条试验记录未进入既有 stride5。
- [measurements.csv](run01/measurements.csv) 按记录、AP、方法保留六对相邻阵元的相位差、理论值与残差、估计角、`R`、`snr` 和所选抽头。
- [metrics.csv](run01/metrics.csv) 保存全量、各 AP、高一致性及分时段结果。[confidence_coverage.csv](run01/confidence_coverage.csv) 保存逐记录的 AP 覆盖。[metadata.json](run01/metadata.json) 保存阵列方向、输入文件状态、配置和校准文件哈希、运行版本与对齐核查。

## 复跑本阶段

模块位于服务器 `/home/dianci/projects/channel_charting/DICHASUS_AoA/stage01_cf02`。输出目录由分析程序新建，下列示例使用 `rerun01`。分析使用 TensorFlow 2.20.0 / NumPy 2.2.6，绘图使用 Matplotlib 3.10.9。原始文件、既有 stride5 和两个基线测试文件以只读方式打开，分析前后输入文件大小和修改时间相同。

```bash
cd /home/dianci/projects/channel_charting/DICHASUS_AoA/stage01_cf02
env CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/dianci/miniconda3/envs/channelcharting-preprocess/bin/python -B -u \
  analyze.py --config config.json --out rerun01

env MPLBACKEND=Agg /home/dianci/miniconda3/envs/radioml_amc_clean/bin/python -B \
  plot.py rerun01 --config config.json
```

阶段状态为 **第一阶段已完成，等待人工确认**。
