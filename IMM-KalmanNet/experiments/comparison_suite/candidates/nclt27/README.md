# NCLT · 27 天多模型融合

从 comparison_suite 目录执行，使用含 CUDA PyTorch 和 NumPy 的环境。Linux 评估子进程在 CUDA 初始化前创建。训练输出目录需为新目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
raw=$HOME/ws_tianji_sharpa/temp/dataset/NCTL
out=$HOME/ws_tianji_sharpa/output/nclt27_gpu
mkdir -p "$out"
python -m candidates.nclt27.download "$raw"
python -m candidates.nclt27.prepare "$raw" "$out/data"
python -u -m candidates.nclt27.train "$out/data" "$out/run" > "$out/train.log" 2>&1
python -m candidates.nclt27.report "$out/run"
```

日期沿用 nclt_gps 的训练、验证、测试目录。使用官方原始传感器，轮速与航向因果采样，角速度取此前 200 ms 均值，5 Hz 递推，1 Hz GPS 只使用上一秒内最新有效观测。参考轨迹仅供训练标定、监督与离线评价。传感器滞后达到 300 ms 的秒段不参加训练窗口采样。训练集 GPS 平移取中位数，估计 R 时将训练残差半径截到训练集第 95 百分位，滤波输入保留异常值。按日计算位移后拼接标定，避免跨天差分。固定 q、陀螺与航向标准差沿用前次实验。2013-04-05 曾用于早期探索，不能称为从未查看的外部盲测。

modes.csv 的每秒工况按优先级划分。参考位移小于 0.1 m 为低速，其余航向变化绝对值达到 10° 为转弯，余下速度变化绝对值达到 0.2 m/s 为加减速，剩余记为平稳。仅作覆盖度诊断，阈值跳变次数不能解释为真实模式切换次数。

同一随机种子的四组使用相同的轨迹窗口。每 20 步从每天各抽取一个 320 s 连续片段，16 s 截断反传，传递状态、协方差、模型概率和 GRU 隐状态。gyro、gps 学习对应测量标准差倍率，pi 学习转移概率修正，full 联合学习三者。采用 FP64，每组独立裁剪梯度。第 0 步为解析 IMM-EKF。每 60 步及终点做全日期验证，最少 300 步，连续 240 步无累计 0.1% 改进时停更，最多 1000 步。按两个验证日期位置 RMSE 等权均值选权重。测试以独立 NumPy 实现整日递推，跳过前 2 秒。

速度复测使用旧两天实验的训练片段，参数为含 fit.npz 和 train.npz 的目录。每种规模预热 2 步，再取 5 步中位数，包括梯度裁剪与 Adam 更新，不含数据加载、传输与验证。

```bash
python -m candidates.nclt27.speed "$HOME/ws_tianji_sharpa/output/nclt_imm_ekf_final_20261214"
```

## 补跑单模型与传统基线

在已完成主实验的目录执行。controls 复用每个日期的原始输入，重新计算传统方法，生成单模型预测缓存。fit_single 使用独立的 paired 目录，存在同名结果时拒绝覆盖。Linux 下先启动 CPU 验证进程，再初始化 CUDA。

```bash
set -e
python -m candidates.nclt27.controls "$out"
python -m candidates.nclt27.check "$out"
for method in knet split; do
  for seed in 17 29 41; do
    python -u -m candidates.nclt27.fit_single "$out" "$method" "$seed"
  done
done
python -m candidates.nclt27.table "$out"
```

- 所有方法使用相同观测日期、传感器标定、初始 GPS 和自然缺测掩码。DR 仅在起点使用 GPS。单模型采用 CTRA，IMM 使用停、CV、CA、CT。标定组沿用主实验先验，失配组令 Q 乘 0.1、GPS R 乘 10、转移矩阵取均匀分布。失配命名表示参数扰动，不预设误差必然增大。
- 自适应组沿用旧版新息协方差匹配。按后验模式权重平均各分支新息平方减投影预测方差，逐轴限于标定方差的 0.1 至 10 倍，以 0.02 更新率平滑到下一时刻的 GPS R。缺测不更新。三组与 CTRA-EKF 均保留相同的鲁棒 GPS 更新。
- KalmanNet 和 Split-KalmanNet 为仓库原作者网络的七维误差状态适配。在无 GPS 校正的 CTRA 名义轨迹上计算 5 Hz 局部雅可比与轮速、陀螺仪、航向更新，串联为 1 s 的误差转移。名义轨迹由当日历史传感器递推。训练窗口开始时按当前 GPS 重置位置误差。校正量通过雅可比传递，不对神经后验重新线性化。有效 GPS 使用按训练 R 对角标准差归一化、半径 2.5 的 Huber 新息。此处有界影响函数与解析 EKF 的增大 R 实现不同，属于系统级对照。两网的 GPS 增益均初始化为仅位置对角 0.05。缺测时只传播，隐藏状态冻结。Split 交替优化两组并截断后验状态梯度。
- 同种子训练片段、损失取样、验证日期、早停阈值及预算上限与主实验一致。两种基线使用 FP32、Adam 1e-4、位置损失，主实验为 FP64、Adam 0.002 并含正则项。每种方法验证包含第 0 步，另存训练后最优权重以区分初始化与学习收益。主表使用原先 IMM-KN 三个种子的完整测试输出，check 核验解析对照重算一致。已查阅过的测试日期只支持探索性比较。

## P0 传统先验标定

```bash
python -m candidates.nclt27.calibrate "$out" "$out/p0"
python -m candidates.nclt27.p0_report "$out/p0"
```

主扫描固定初始位置协方差，分别缩放整组过程噪声 Q 与 GPS 观测协方差 R，不改轮速、陀螺仪、航向噪声和鲁棒门控。候选转移矩阵含原矩阵、均匀矩阵与训练工况代理矩阵。后者逐日统计相邻秒切换次数，加一平滑后以 0.8I + 0.2P 近似换算为 200 ms 转移，不是精确矩阵根。CTRA-EKF 只有单模型，无转移可调。

验证集先做单因素和联合选择，再写入 frozen.json，最后执行测试。原失配配置另做 2×2×2 全因子诊断及独立初始协方差复现。results.json 对照旧版标定、失配、自适应及单模型的三日结果后才写入。只扫描协方差整体倍率与有限几个转移先验，不宣称全局最优。此前实验已查看过测试日期，不宜将多轮探索结果作为独立盲测证据。

首轮三类解均位于 Q、R 边界，固定首轮选中的转移矩阵，额外扫描一次。下列命令生成扩展结果与分日敏感性表。

```bash
python -m candidates.nclt27.refine "$out"
python -m candidates.nclt27.compare_priors "$out"
```

## 观测可用性与时序特征（Observation Availability and Temporal Features）

可选输入版本。默认命令仍使用旧特征和旧模型结构，历史结果无需转换。新模型使用独立目录，权重由 TimingPolicy 加载。

```bash
python -m unittest candidates.nclt27.test_timing
python -m candidates.nclt27.train "$out/data" "$out/run_timing" --timing
```

对预定观测时刻 t，令 j 为此前最近的有效观测时刻。直接输入有效掩码和更新前间隔的 log1p 值（时间单位为秒），差分输入为有效观测间的有符号二维变化率 (z_t − z_j)/(t − j)。首帧间隔和变化率为零。缺测时仅变化率置零，掩码为零且间隔继续累计。正常的 200 ms 预测步不构成一次缺测。恢复标志暂不单列。实现中各输入分量裁剪到 [−6, 6]。

GRU 使用历史轮速、角速度、轮速与角速度差分、角速度绝对值、环绕处理后的航向差分，以及上述四个观测特征。当前帧的四个观测特征只进入 R 修正头，更新前即可使用。网络输入按整段构造后切成截断反传窗口，避免重置跨窗口的缺测计时。此选项仅用于验证特征设计，沿用原训练器的解析先验，不含 P0 扩展标定或自适应残差训练。
