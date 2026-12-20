# S1 原始 CSI 读取与阵列几何核查

S1 逐批完整读取 cf02、cf03、cf04 的 **83,403 条** DICHASUS rev2 记录。原始复数频域 CSI 按官方通道映射组织为 **`[83403, 4, 2, 4, 1024]`**，并逐批逆排列，与读出的原始通道数据逐值相等。实验目录独立于 `ChannelCharting_RealWorld`。本阶段的 CSI 只完成复数组合和重排，未施加相位或时间校准。

## 数据字段与记录数

源目录为 `/mnt/sda2/mydata/CSI_data`。每个采集文件是独立的 TFRecords 文件，阵列规格保存在 `spec.json`，校准系数保存在对应的 `reftx-offsets-dichasus-cf0x.json`。`raw_index` 是从 TFRecords 文件开头计数的零基索引，和 `file_number` 组成原始记录键。`timestamp_s` 使用采集活动的统一时钟。 [DICHASUS cf0x 数据与读取说明](https://dichasus.github.io/datasets/data/dichasus-cf0x/)

| 文件 | 记录数 | 起始时间 (s) | 末尾时间 (s) | 时间步长中位数 (ms) | 对应既有 stride5 |
|---|---:|---:|---:|---:|---:|
| cf02 | 18,602 | 25106.904 | 26048.039 | 48.828 | 3,721 |
| cf03 | 22,643 | 26291.545 | 27477.961 | 48.828 | 4,528 |
| cf04 | 42,158 | 27744.023 | 30306.600 | 48.828 | 8,432 |

| 字段 | 文件中格式 | S1 读出及排列 |
|---|---|---|
| CSI | 每条 `[32,1024,2] float32`，末轴为实部和虚部 | `[N,4,2,4,1024] complex64`，轴为样本、AP、行、列、频点 |
| UE 真值 `pos-tachy` | 每条 `[3] float64` | `ue_xyz_m [N,3]`，原始 DICHASUS 三维坐标，单位 m |
| 时间 `time` | `float32` 标量 | `timestamp_s [N]`，单位 s |
| 通道 `snr` | 每条 `[32] float32`，原通道顺序 | `[N,4,2,4] float32`，与 CSI 对应阵元位置，保留原值 |
| 文件、原始索引 | 文件名与文件内顺序 | `file_number [N] uint8`，`raw_index [N] int64` |
| 位置插值时间 `gt-interp-age-tachy` | `float32` 标量 | `tachy_interp_age_s [N]`，单位 s |
| CPO、STO | 各采集文件各有两组 `[32]` 向量 | 每个系数均保留文件、AP、行列和原始通道号，共 96 条阵元校准行 |

三个文件均无重复时间戳。CSI、UE 坐标和通道 SNR 全部为有限值。SNR 原值的 P5、P50、P95 分别为 1.62、16.44、26.27。用精确时间戳成功对齐全部 16,681 条旧 stride5 记录。将原始坐标按复现脚本的矩阵转换后，与旧 UE 坐标逐值一致。表中的实测时间步长是以文件内 float32 时间戳求差得到，官方列出的标称测量间隔为 48 ms。 [官方测量间隔](https://dichasus.github.io/datasets/data/dichasus-cf0x/)

## 四个 AP 与子载波

载频为 **1,272,000,000 Hz**，带宽为 **50,055,865.92 Hz**，1024 个 OFDM 子载波的间隔为 **48,882.6815625 Hz**。原始末轴采用 FFT 排列，零频点在索引 0，有符号频点编号依次是 `0…511, −512…−1`。对末轴执行 `fftshift` 后，按 `−512…511` 从低频到高频排列，中心载频在索引 512。标称频率按 `f_c + signed_bin × bandwidth/1024` 计算。[frequency_bins.csv](run01/frequency_bins.csv) 列出两种索引与标称频率。 [DICHASUS 规格](https://dichasus.github.io/datasets/data/dichasus-cf0x/) · [官方 FFT 移位示例](https://dichasus.github.io/tutorials/tutorial/calibration/)

| AP | 阵列中心 `(x, y, z)` m | 阵列朝向 `(x, y, z)` | 右向 `rightvector` | 上向 `upvector` | 水平 × 垂直间距 |
|---|---|---|---|---|---|
| A | `(2.6747, -13.8973, 1.5601)` | `(-0.4500, 0.8925, 0.0323)` | `(-0.8930, -0.4494, -0.0224)` | `(-0.0020, -0.0372, 0.9993)` | `0.118 × 0.118 m` |
| B | `(-11.2503, -9.6890, 1.5336)` | `(0.7958, 0.6053, 0.0184)` | `(-0.6055, 0.7958, 0.0044)` | `(-0.0075, -0.0206, 0.9998)` | `0.118 × 0.118 m` |
| C | `(-1.5314, -15.0595, 1.5772)` | `(0.2111, 0.9773, 0.0169)` | `(-0.9775, 0.2110, 0.0053)` | `(-0.0049, -0.0163, 0.9999)` | `0.118 × 0.118 m` |
| D | `(-12.6844, -4.4833, 1.7898)` | `(0.9937, -0.0848, 0.0734)` | `(0.0840, 0.9964, 0.0142)` | `(-0.0747, -0.0114, 0.9971)` | `0.118 × 0.118 m` |

阵列从正面看，行 0 在上，列 0 在左。以中心为原点，阵元位置由 `(col − 1.5) × dx × right_hat + (0.5 − row) × dy × up_hat` 推算。`geometry.json` 保存元数据原值、原始通道表和逐阵元三维坐标。32 个通道号各出现一次，官方右向与 `up × front` 的方向一致。 [官方阵列配置](https://dichasus.github.io/datasets/data/dichasus-cf0x/#antenna-configuration)

![四个 AP 的前视阵元编号及相邻对](run01/array_channel_mapping.png)

每个 AP 建立 **6 个水平对和 4 个垂直对**。水平对统一左到右，垂直对统一下到上。[adjacent_pairs.csv](run01/adjacent_pairs.csv) 保存 40 个有向对的起终点行列、原始通道号和三维基线向量。例如 A 的第一对水平通道是 `6→2`，第一对垂直通道是 `28→6`。

![cf02–cf04 的 UE 轨迹与 AP 位置及朝向](run01/ue_trajectories_ap_orientation.png)

轨迹图使用官方原始坐标的 XY 俯视投影，三角为 AP 中心，箭头为三维朝向的水平投影。颜色表示文件内归一化的采集时间。

## 既有预处理与校准边界

现有 `preprocess_dichasus.py` 对每个文件先将实虚部组合并将频点移位，再按 `--compensate-global-sto` 决定是否执行公共 STO 补偿。随后使用该文件的阵元级 CPO/STO，按物理阵元顺序重排，并用时域延迟扩展条件过滤。三文件合并后按 `stride` 抽取，做 IFFT，保留 `[507,520)` 的 13 个时域抽头，按时间排序并保存 `H.npy`。复现代码对 UE 和 AP 的 XY 坐标应用同一个旋转矩阵。`main.py` 使用 `fe_method='abs'` 时，会从磁盘读入复数抽头后在内存中计算幅度特征。

已核查的 `rev2-sto-corrected/stride5/H.npy` 为 **`[16681,32,13] complex64`**。它仍包含时域复数值，已经过公共 STO 补偿与阵元级校准。原始 1024 点复数频域观测应从 TFRecords 读取。

| 操作 | 现有实现与参数作用域 |
|---|---|
| 公共 STO 补偿 | 对每条记录的已移位 CFR，在 32 个通道和相邻频点上求 `g = angle(sum(H[:,k+1] × conj(H[:,k])))`，对同一条记录的所有通道共同乘 `exp(-j × g × k)`。用于移除 rev2 共享的相位斜率。 |
| 阵元级 REFTX 校准 | 对采集文件 `f` 的原始通道 `m`，按官方教程在 FFT 移位后的索引 `k∈[0,1023]` 乘 `exp(j × (CPO[f,m] + 2π × STO[f,m] × k/1024))`。CPO 单位 rad，STO 单位为采样点。每个采集文件各取自己的系数，通道 0 为偏移参考。 |

同一条记录的公共因子在同一频点的跨阵元共轭乘积中相消，阵元级校准项一般会保留在这一乘积中。后续从原始 CFR 开始时，可按处理需要各应用一次。从已有补偿版 `H.npy` 开始时，应直接沿用它的校准状态，以免叠加。同样，在物理阵元排列上使用校准向量时，向量必须按 `geometry.json` 的通道映射重排。[element_calibration.csv](run01/element_calibration.csv) 同时记录原始通道与物理位置。 [官方 rev2 公共 STO 说明](https://dichasus.github.io/tutorials/tutorial/rev2-datasets/) · [官方阵元级校准公式](https://dichasus.github.io/tutorials/tutorial/calibration/)

## 产物与复跑

- [all_records_metadata.npz](run01/all_records_metadata.npz) 保存全部记录的坐标、时间戳、SNR、文件编号、原始索引和 `stride5_index`。未被 stride5 保留的索引为 `-1`。
- [csi_examples_native.npz](run01/csi_examples_native.npz) 保存每个文件的首末记录，共六条原始频序的物理排列复数样例。完整 CSI 使用 `read_s1.iter_batches()` 按批访问，默认保留原始频序，`shifted=True` 可返回升频序。这样的交付避免额外占用约 21.9 GB 的重复 CSI 存储。
- [s1_statistics.json](run01/s1_statistics.json) 保存完整扫描、逆排列校验、运行版本、数据文件状态和校准及既有源码的 SHA-256。

```bash
cd /home/dianci/projects/channel_charting/DICHASUS_AoA/S1_raw_geometry
env CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/dianci/miniconda3/envs/channelcharting-preprocess/bin/python -B -u \
  read_s1.py --config config.json --out rerun01

env MPLBACKEND=Agg /home/dianci/miniconda3/envs/radioml_amc_clean/bin/python -B \
  plot_s1.py rerun01
```

**S1 已完成，等待人工确认。**
