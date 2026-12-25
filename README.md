# AOA

## S5 数据在什么位置

服务器用 `ssh zjut` 登录。工程目录是 `/home/dianci/projects/channel_charting/DICHASUS_AoA`。

| 数据 | 服务器位置 | 用途 |
| --- | --- | --- |
| DICHASUS 原始复数 CSI | `/mnt/sda2/mydata/CSI_data/` 下的 `dichasus-cf02.tfrecords`、`dichasus-cf03.tfrecords`、`dichasus-cf04.tfrecords` | 每条记录有 32 路、1024 子载波复数 CSI，以及 UE 坐标、时间戳和 SNR。同目录的 `spec.json` 和 `reftx-offsets-dichasus-cf0{2,3,4}.json` 保存阵列元数据和校准系数 |
| 原始 stride5 训练输入 | `/mnt/sda2/mydata/ChannelCharting_RealWorld_processed/rev2-sto-corrected/stride5/` | `H.npy` 是 `[16681,32,13]` 的复数 CIR。`timestamps.npy`、`UE_pos.npy`、`AP_pos.npy`、`bounding_boxes_APs.npy` 在同一目录。S5-B/C 使用这一版输入 |
| 几何与方向观测 | [S1 阵列几何](S1_raw_geometry/run01/geometry.json)、[S3 观测](S3_geometry_phase/run01/s3_observations.npz)、[S4 方向估计](S4_classical_aoa/run01/aoa_estimates.npz)、[S5-A 方向观测](S5A_geometry_loss/run01/observations.npz) | S5-A 把方向观测对齐到旧 stride5 的精确记录。UE 真值另存为 `S5A_geometry_loss/run01/truth_eval.npz` |
| 固定划分和训练方案 | [split_indices.npz](S5B_joint_training/run01/split_indices.npz)、[selected_plan.json](S5B_joint_training/run01/selected_plan.json) | 共 16,681 条记录。正式训练 13,345 条，测试 3,336 条。扫参用其中 10,676 条训练、2,669 条验证。文件号、原始索引和时间戳可用于逐条核对 |
| S5-D / S5-E1 输入与观测 | [S5-D 数据](S5D_ap_async/run01)、[S5-E1 观测](S5E1_calibration_ablation/run01/calibration_observations.npz) | S5-D 从 TFRecords 重建 `local/H.npy`、`async/H.npy` 和方向观测。S5-E1 从相同的 TFRecords 重建 C0–C3，输出逐记录方向、主峰、能量、功率和质量掩码 |

复现时沿用保存好的 stride5 记录键和划分。原流程在抽样前做过筛选，直接按原 TFRecords 的间隔取第 5 条会得到不同的样本。

## 在服务器上手动复现

先执行一次下面的设置。随后任选一条实验命令即可。每次在 `$HOME/s5-repro.XXXXXX` 下建立新的运行目录，复用已完成的前置阶段，结果写入本次目录下的 `run01/`。

```bash
ssh zjut
export S5_PROJECT=/home/dianci/projects/channel_charting/DICHASUS_AoA
export S5_TF=/home/dianci/miniconda3/envs/channelcharting-preprocess/bin/python
export S5_PY=/home/dianci/miniconda3/envs/radioml_amc_clean/bin/python
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

s5_run() (
  set -e
  stage=$1
  shift
  test -f "$S5_PROJECT/$stage/config.json"
  scratch=$(mktemp -d "$HOME/s5-repro.XXXXXX")
  repo="$scratch/DICHASUS_AoA"
  mkdir -p "$repo/$stage"
  ln -s "$(dirname "$S5_PROJECT")/ChannelCharting_RealWorld" "$scratch/ChannelCharting_RealWorld"
  for dep in S1_raw_geometry S3_geometry_phase S4_classical_aoa S5A_geometry_loss \
             S5B_joint_training P2_baseline_audit S5C_geometry_ablation S5D_ap_async; do
    if [[ "$dep" != "$stage" ]]; then ln -s "$S5_PROJECT/$dep" "$repo/$dep"; fi
  done
  for file in "$S5_PROJECT/$stage/"*.py "$S5_PROJECT/$stage/"*.json "$S5_PROJECT/$stage/"*.sh; do
    if [[ -f "$file" ]]; then cp -- "$file" "$repo/$stage/"; fi
  done
  if [[ "$stage" == S5B_joint_training ]]; then
    ln -s "$S5_PROJECT/$stage/legacy" "$repo/$stage/legacy"
  fi
  cd "$repo/$stage"
  printf 'Run directory: %s\n' "$PWD"
  "$@"
)
```

以下训练实验使用 CUDA GPU。S5-A 和 S5-E1 仅做离线计算。

### S5-A · 方向几何损失和网格搜索

```bash
s5_run S5A_geometry_loss bash -ec '
  CUDA_VISIBLE_DEVICES=-1 "$S5_TF" -B prepare_s5a.py --config config.json --out run01
  "$S5_PY" -B grid_s5a.py --config config.json run01
  "$S5_PY" -B stats_s5a.py --config config.json run01
  "$S5_PY" -B plot_s5a.py --config config.json run01
'
```

如只想复现网格搜索和图表，可把第一条命令换成 `mkdir run01; cp "$S5_PROJECT/S5A_geometry_loss/run01/"{observations.npz,truth_eval.npz,alignment.json} run01/`。

### S5-B · 联合训练

```bash
s5_run S5B_joint_training env PYTHON_BIN="$S5_PY" bash run_suite.sh
```

该入口依次完成验证集扫参、锁定方案、10 种子正式训练、测试和画图。训练读取已有 S5-A 观测和原 P2 的划分参照。完整训练结束后查看 `run01/summary_scores.csv`。

### S5-C · 几何联合消融和双边定位降权

```bash
s5_run S5C_geometry_ablation bash -ec '
  "$S5_PY" -B train_s5c.py
  "$S5_PY" -B evaluate_s5c.py
  "$S5_PY" -B report_s5c.py
'

s5_run S5C_bilateration_weight_validation bash -ec '
  "$S5_PY" -B run_validation.py
  "$S5_PY" -B report_validation.py
'
```

第一组重跑 D7–D9。第二组只做验证集上的四档降权实验。两者从原 S5-B 归档读取对照和已锁定权重。

### S5-D · AP 间异步

```bash
s5_run S5D_ap_async bash -ec '
  DATA_PYTHON="$S5_TF" TRAIN_PYTHON="$S5_PY" bash run_suite.sh
  "$S5_PY" -B plot_seed_charts.py
'
```

从原始 CSI 重建 Local 和 Async，对 P2、D2、D6 各跑两个条件和 10 个种子。汇总在 `run01/S5D_REPORT.md`，P2/D2 十种子图在 `run01/figures/`。

### S5-E1 · 四组校准消融

```bash
s5_run S5E1_calibration_ablation bash -ec '
  CUDA_VISIBLE_DEVICES=-1 "$S5_TF" -B prepare_e1.py
  "$S5_PY" -B report_e1.py
'
```

C3 会逐记录核对 S5-D 的 Local 输入。报告和图表在 `run01/S5E1_REPORT.md` 旁边。现有结果可直接查看 [S5-A](S5A_geometry_loss/S5A_REPORT.md)、[S5-B](S5B_joint_training/S5B_REPORT.md)、[S5-C](S5C_geometry_ablation/S5C_REPORT.md)、[降权实验](S5C_bilateration_weight_validation/S5C_BILATERATION_WEIGHT_REPORT.md)、[S5-D](S5D_ap_async/run01/S5D_REPORT.md) 和 [S5-E1](S5E1_calibration_ablation/run01/S5E1_REPORT.md)。

## 已完成实验概要

### 阵列核查与方向估计

| 阶段 | 目的 | 实验内容 | 主要结果 |
| --- | --- | --- | --- |
| [cf02 先导实验](stage01_cf02/REPORT.md) | 判断原始 CSI 的阵内相位差能否用于测角 | 从 cf02 抽取 2,067 条原始记录，对比未校准 CFR、REFTX 校准 CFR 和校准后的最强 CIR 抽头。 | 校准使水平投影角 MAE 从 33.71° 降至 11.48°。按本阶段的相位一致性筛选后，MAE 为 3.42°，覆盖 28.76% 的 AP 观测。 |
| [S1 · 原始 CSI 与阵列几何](S1_raw_geometry/S1_REPORT.md) | 核实阵元位置、通道映射和 stride5 样本来源 | 读取 cf02–cf04 的复数 CSI、坐标、时间戳和 SNR，按四个 2×4 阵列重排，并核查现有 CIR 的预处理。 | 83,403 条原始记录通过通道逆排列核查，16,681 条 stride5 记录精确对齐。确认载频 1.272 GHz、阵元间距 0.118 m，以及已有 `H.npy` 中的 13 个复数 CIR 抽头。 |
| [S2 · 相邻阵元相位差](S2_pair_phase/S2_REPORT.md) | 判断相位差在频率、时间和空间上的稳定性 | 在相同的 128 个有效子载波上，对比原始 E0、公共 STO E1 和官方逐通道校准 E2，统计每个 AP 六对水平阵元。 | E2 把子载波相位一致性中位数从 0.826 提升到 0.949。E1 与 E0 的相位差在浮点精度内一致。相距小于 0.1 m 的记录在 E2 下仍有 31.41° 的平均绝对相位变化。 |
| [S3 · 实测相位与几何参考](S3_geometry_phase/S3_REPORT.md) | 检查相位差的几何准确性及可用覆盖 | 用实际子载波频率和精确阵元路径差计算参考相位，对比单对、六对等权与加权融合，扫描基于相位一致性和 SNR 的质量门限。 | 原 stride5 测试集上，E2 六对加权融合的相位 MAE 为 28.32°。联合筛选后降至 10.36°，保留 29.63% 的 AP 观测，77.22% 的记录至少有一个合格 AP。 |
| [S4 · 传统 AoA 估计](S4_classical_aoa/S4_REPORT.md) | 将阵内相位差转换为方向余弦，并检查垂直阵元的作用 | 对比固定单对、六对水平融合和水平加垂直联合估计，使用验证集确定垂直筛选门限。 | 合格观测上，六对等权的水平投影角 MAE/P95 为 3.59°/9.46°。在固定前半空间条件和双轴筛选下，三维方向夹角 MAE 为 6.41°，对应 18.97% 的测试 AP 观测。 |

### 方向约束、信道图谱与基线排查

| 阶段 | 目的 | 实验内容 | 主要结果 |
| --- | --- | --- | --- |
| [S5-A · 几何损失网格验证](S5A_geometry_loss/S5A_REPORT.md) | 检查方向损失能否在真实位置附近提供约束 | 固定 UE 高度，以 0.10 m 网格对比方向余弦、圆周相位、质量筛选、双轴约束及理想方向参照。 | 至少有两个合格水平 AP 的 33.69% 测试记录中，筛选后的水平余弦和圆周相位定位 MAE 均约 1.06 m。只有一个合格 AP 时容易出现远处的低损失解。 |
| [S5-B · 方向损失联合训练](S5B_joint_training/S5B_REPORT.md) | 验证方向信息能否改善信道图谱的绝对定位 | 固定原 stride5 划分、幅度特征和 FCNet。用验证集锁定损失权重，对 B1、B2、P2 和各方向损失组做十种子对照。 | 测试 MDE 为 D2 0.422 ± 0.002 m、D6 0.487 ± 0.006 m、P2 3.269 ± 0.779 m。D2 和 D6 均无镜像，P2 有 9/10 个镜像种子。 |
| [P2 基线审计](P2_baseline_audit/P2_BASELINE_AUDIT_REPORT.md) | 排查历史 P2 与 S5-B 结果的差距 | 核对数据、指标、损失和 AP 约束，重放已存模型，并用训练集拟合对齐变换做诊断。 | 两轮输入和几何约束一致，同 seed 10 的 MDE 为 1.379 m 和 1.387 m。允许反射的刚性诊断将 S5-B 的 MDE 从 3.269 m 降至 2.052 m，误差还包含图谱形变。 |
| [P2 原版／批量后端配对](P2_backend_pair/P2_BACKEND_PAIR_REPORT.md) | 判断训练后端是否导致镜像 | 复跑历史原版 seed 10，并对 seed 10、11、12 配对比较两个后端，固定划分、初始化、三元组顺序和超参数。 | 原版 seed 10 的预测和训练损失逐值复现。两个后端均在 seed 11、12 出现镜像，三个配对种子的 MDE 差均在 0.02 m 以内。 |
| [S5-C · 联合消融](S5C_geometry_ablation/S5C_REPORT.md) | 验证原 P2 几何损失与 D2 是否互补 | 在 D2 上加双边定位（D7）、LoS 边界框（D8）或两者（D9），每组跑十个配对种子。 | D2、D7、D8、D9 的测试 MDE 分别为 0.422、0.486、0.422、0.492 m。边界框组基本持平，加入双边定位的两组在十个种子上均退化。 |
| [S5-C 补充 · 双边定位降权](S5C_bilateration_weight_validation/S5C_BILATERATION_WEIGHT_REPORT.md) | 检查降低双边定位权重能否带来收益 | 仅改变双边权重，比较 0.01、0.05、0.1、0.3，每档三个种子，共 12 次训练，只在验证集评价。 | 新增配置中 0.1 的 MDE 最低，为 0.4442 ± 0.0030 m。D2 只有一份同协议验证存档，同 seed 差约 0.3 mm，证据不足以确认稳定收益。 |

### AP 间异步与校准消融

| 阶段 | 目的 | 实验内容 | 主要结果 |
| --- | --- | --- | --- |
| [S5-D · AP 间异步模拟](S5D_ap_async/run01/S5D_REPORT.md) | 分别评估 AP 间异步对方向估计和定位的影响 | 保留同一发包的记录配对，在阵内校准后注入各 AP 独立相位和采样时偏，对 P2、D2、D6 分别做十种子重训和固定权重评估。 | D2 水平估计方向余弦最大变化为 3.13×10⁻⁷，Q1 掩码一致。Local→Async 重训时，P2、D2、D6 的 MDE 分别为 3.577→2.337、0.503→0.699、0.556→0.694 m。直接把 Local 的 D2 用于 Async 时，MDE 升至 4.164 m。 |
| [S5-E1 · 校准消融](S5E1_calibration_ablation/run01/S5E1_REPORT.md) | 区分阵元相对校准和 AP 公共 STO 对测角及特征的作用 | 从原始复数 CSI 比较未校准、仅 AP 公共 STO、仅阵元相对 CPO/STO、两者同时使用四组。 | 相对阵元校准将水平投影角 MAE 从 40.00° 降至 11.54°，Q1 覆盖从 0% 升至 29.63%。公共 STO 把固定窗口的平均能量保留率从约 1% 提升到约 91%，方向余弦和 Q1 掩码保持一致。C3 逐记录复现 S5-D Local。 |
| [S5-E2 · 异步扰动恢复](S5E2_async_recovery/run01/S5E2_REPORT.md) | 验证各 AP 独立估计并补偿公共 STO 能否恢复 Local 模型的定位精度 | 固定 S5-D Local 的 P2、D2 各 10 个种子。R0 为原始 Local，R1 仅注入各 AP 的公共相位，R2 仅注入各 AP 的公共 STO，R3 同时注入两者并复现 Async，R4 仅用 R3 中各 AP 自身的八通道 CSI 估计并补偿 STO。 | 五组 Q1 掩码一致，合格观测的水平投影角 MAE 均为 3.59°。R1 与 R0 的定位结果一致，R2 复现 R3 的退化。R4 把 13 抽头能量保留率从 80.04% 恢复到 91.85%，P2 和 D2 的测试 MDE 分别从 5.002 m、4.164 m 恢复至 Local 的 3.577 m、0.503 m。 |
