# NCLT 四模型 IMM-EKF

在 comparison_suite 下运行。需要 NCTL 目录中两天的原始压缩包和参考 CSV，使用项目虚拟环境中的 NumPy、PyTorch、Matplotlib。指定未使用的输出目录。

```bash
../../../.venv/bin/python -m unittest candidates.imm_ekf.test_filter
bash candidates/imm_ekf/run.sh "$HOME/ws_tianji_sharpa/temp/dataset/NCTL" "$HOME/ws_tianji_sharpa/output/nclt_ekf_$(date +%Y%m%d_%H%M%S)"
```

状态为北、东位置，带符号车速，航向，角速度，陀螺仪偏置，纵向加速度。所有分支均使用中点离散的非线性运动学及对应雅可比。STOP 强衰减车速，CV 抑制转率和加速度，CA 保留加速度，CT 保留转率。CTRA 单模型同时保留转率和加速度。各分支的衰减系数、过程噪声及固定转移矩阵见 filter.py。IMM 每步混合均值和协方差，角度使用圆周均值及最短角差，按新息高斯似然更新模型概率。GPS 各分支共用基于混合新息的 Huber 型降权。缺测时继续轮速和惯性更新。

5 Hz 更新平均轮速及陀螺仪（角速度加偏置），1 Hz 更新 MS25 航向及有效 GPS。原始读数和 200 ms 均值分别运行。均值由上一时间段 50 Hz 因果保持的 10 个值计算。参考位置和航向只用于标定、验证、评分。使用 2012-01-08 前 75% 的数据拟合 GPS 平移和协方差、轮速倍率及航向偏差，剩余部分从首个有效定位开始验证。每方案在 3 个位置过程噪声、2 个航向观测噪声、3 个角速度观测噪声组合中按验证位置 RMSE 选择。2013-04-05 从首个有效 GPS 起连续测试。以参考位移至少 0.1 m 且一秒内净航向变化至少 10° 定义转弯代理标签，无四类模式真值。单日结果仅作探索。

输出 SUMMARY.md、overview.pdf/png、各方案 JSON 及轨迹 NPZ。x 和 u 为 5 Hz 状态及概率，分支顺序 STOP/CV/CA/CT。turn 从 1 Hz 序列索引 2 开始，对应 u[::5][2:]。check 是位置过程噪声和航向噪声固定时的敏感性对照。

## 七维神经 IMM-EKF 试验

需要先运行上面的解析基线，以其输出目录为输入。下例从 comparison_suite 运行。新输出路径不能与之前训练目录重叠。

```bash
src="$HOME/ws_tianji_sharpa/output/nclt_imm_ekf_final_20261214"
dest="$HOME/ws_tianji_sharpa/output/neural_ekf_$(date +%Y%m%d_%H%M%S)"
JOBS=15 bash candidates/imm_ekf/neural.sh "$src" "$dest"
```

这是基于 v2.1 残差参数化思想的新七维实现。使用解析 IMM-EKF 的区间平均角速度方案，qpos=0.035 m，角速度标准差 0.12 rad/s，航向标准差 0.35 rad。所有方案共享四个模式、Q、初值、GPS 鲁棒权重规则和测量时序。GRU 输入仅使用前一个采样时刻及以前的轮速、角速度、变化量、航向差、GPS 有效性、两次有效 GPS 的位置差和时间间隔、距最近一次定位的时长。没有把参考轨迹、模式标签、离线平滑结果或未来观测输入网络。GRU 可流式运行，评测时为提速批量计算单向序列，因果性由前缀测试检查。GPS 缺测时不做 GPS 更新，轮速和惯性信息继续递推。

24 维 GRU 输出经 tanh 限幅。两个标量分别给陀螺仪及 GPS 观测标准差乘以 exp(1.2 δ)，GPS 两个轴共用比例，保留原协方差相关性。16 个转移残差按行执行 softmax(log Π + 1.5 δ)。五种方案分别启用陀螺仪、GPS、两个噪声、转移矩阵、全部。测量更新和协方差传播仍为解析方程。训练用 PyTorch 全精度可微递推，评测用 NumPy。零输出层初始化即解析滤波，不另做蒸馏。损失为按 GPS 协方差迹归一化的位置均方欧氏误差、0.25 倍逐行 KL 散度和 0.002 倍对数标准差修正均方值之和。

按时间划分 2012-01-08，前 4191 个 1 Hz 时刻为训练，后 1398 个时刻为验证。每步采样 8 个首帧有 GPS 的 16 s 片段，损失统计第 4 至 16 秒。不同方法在同种子下采样完全相同。Adam 学习率 0.002，梯度范数上限 1，240 次更新，每 60 步按完整验证段位置 RMSE 选模，包括第 0 步。测试日 2013-04-05 全程连续，前两帧不评分。报告三种子均值和样本标准差。此为小预算探索性验证，不能据此推断模型已收敛。

每个目录的 best.pt 为验证选择的参数，history.json 为验证记录，track.npz 保存状态 x、模式概率 u、标准差倍率 factors 和实际转移矩阵 pi。factors[n] 与 pi[n] 作用于从第 n 到 n+1 帧的更新。汇总脚本独立从保存的轨迹重算误差。

## 320 秒连续训练与预算对照

```bash
src="$HOME/ws_tianji_sharpa/output/nclt_imm_ekf_final_20261214"
dest="$HOME/ws_tianji_sharpa/output/nclt_tbptt_$(date +%Y%m%d_%H%M%S)"
JOBS=8 bash candidates/imm_ekf/tbptt.sh "$src" "$dest"
```

用 20 个相邻的 16 s 片段组成 320 s 序列。片段之间传递各分支状态、协方差、后验模式概率、GRU 隐藏状态，并截断反向传播。特征在整个序列上因果计算。每批 8 条序列，每 16 s 做一次参数更新，故 240 次更新对应 12 批长序列。每段损失仍取第 4 至 16 秒，使监督位置数与短片段方案一致。序列之间重新初始化。所有任务均在独立 CPU 进程中运行。

- reset 和 paired 共享相同起点，要求每段起始帧都有 GPS。reset 对每段重新初始化全部状态和特征历史；paired 跨段连续递推。这两组专用于对照历史传递效果，边界采样要求会降低长缺测覆盖。
- natural、outage、score、joint 只要求序列开头有 GPS。natural 采用自然缺测。outage 以 50% 概率对每条序列增加一段 30、60、120、180 或 240 s 的 GPS 遮挡。score 增加 GPS 新息损失。joint 同时启用两项。模拟缺测先于特征构造，仅用于训练。
- 新息损失为 0.02 倍的有效 GPS 帧平均得分。先对各模式预测位置做矩匹配并计入分支均值离散度，将观测协方差加入得到 S。使用白化新息范数的 Huber 损失（阈值 2.5）加 0.5 log det S。计算发生在 GPS 鲁棒降权和更新之前。失观帧无此损失。
- gyro、gps、pi 是与 natural 相同采样下的单分支消融。仅按验证集整段位置 RMSE 选模。每 60 步评测，至少 300 步。如果最近 240 步未使最佳验证误差累计相对改善 0.1%，则提前停止。上限 1000，保留第 0 步、240 步预算内最优权重、完整预算内最优权重。测试日不参与停止或选模。
- SUMMARY.md 给出两种预算的配对结果，metrics.csv 逐种子列出测试指标，validation.csv 含每次验证记录。best.pt 和 at240.pt 为对应权重；若相同步数选中了同一权重，测试轨迹仅存一次。
