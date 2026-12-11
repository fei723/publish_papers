> Split修订说明（2026-12-11）：旧Pilot对Split使用了位置损失，结合其状态detach导致速度输出层零梯度。旧结果保留审计，但不能作为有效官方baseline成绩。当前训练入口已恢复全状态监督并检查目标版本；详见上级development/exp1/SPLIT_DIAGNOSIS.md。

# 当前 benchmark 主工作区

统一入口：从 experiments 目录运行 `python benchmark.py --help`。日常优化只修改 candidates 中自己的版本；vendor、reference_code 和 releases 保持冻结。

# 官方神经滤波对比实验（5090 → Mac）

此目录可独立复制，统一保存官方源码、实验输入、适配器、训练权重和结果。论文正文及原有图表不在本次修改范围内。按用户最新要求不整合 FilterNet。

## 方法与来源

| 目录/方法 | 实现 | 当前定位 |
|---|---|---|
| `vendor/KalmanNet_TSP` | 官方网络 architecture 2，源码原样保存 | 单模型神经增益滤波基线 |
| `vendor/Split-KalmanNet` | 官方双分支网络，源码原样保存 | 单模型神经增益滤波基线 |
| `adapters/official.py` | 调用以上网络，统一维度/初始化；Split 增加 GPU 批量运算 | 适配层，非第三种方法 |
| `references/joint_qr` | 前次探索性改进的 IMM 内部 Q/R 学习权重和测试记录 | 本文方法候选，不能直接等同于旧稿 IMM-KN |
| `inputs/previous/runs` | 前次冻结的传统 IMM 和旧模型记录 | 协议与传统基线参考 |

精确上游提交和未改源码的 SHA256 见 `SOURCES.json`。不复制上游 Git 历史、作者演示数据与示例预训练权重；统一任务使用本目录内的实验输入重新训练。源文件名称包含 NCLT 不表示本次运行 NCLT。

## 可重复运行

需要 Python 3.10+、NumPy、PyTorch、Matplotlib、pytest。5090 使用已验证的 CUDA 13 / PyTorch 2.14 环境；Mac 可用 CPU 检查与推理。请按各自硬件安装合适的 PyTorch，不要安装 vendor 中陈旧的整套依赖。

```bash
cd IMM-KalmanNet/experiments/comparison_suite
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
# 训练要求 CUDA，默认 seed=17，每组 1000 次更新；新输出目录避免覆盖旧权重
PYTHON_BIN="$PWD/.venv/bin/python" bash run_pilot.sh
# 单独入口
python run.py select --dataset cvct
python run.py train --dataset cvct --method knet --steps 1000 --seed 29
python run.py evaluate --dataset cvct --method knet --seed 29
python report.py
```

`knet` 对应 KalmanNet，`split` 对应 Split-KalmanNet；数据集参数为 `cvct`、`rml`、`mujoco`。`run_matrix.py --seeds 17 29 41 --jobs 3` 可扩展为多个训练种子，已有完成结果会跳过；中断训练目录不会被覆盖。已归档的结果放 `releases/pilot_20261211/`。新运行写入被忽略的 `runs/`，报告脚本显式指定来源，避免覆盖归档。

## 统一协议与边界

- 与前次修正实验使用相同训练/验证/测试划分、观测噪声、测试随机种子与前两帧剔除规则；无测试集调参，无真实初始状态注入。
- 网络只读取当前及历史观测；首帧有噪位置用于平移归一化，并在输出后还原。真实状态只用于训练损失和离线指标。
- 官方两个方法为**单模型**，IMM 为多模型。通过训练残差估计 Q，在验证集网格选择单个运动模型 A 与 Q 倍率；选择记录完整保留。该结构差异需要在正式论文中解释。网络默认内部先验按作者实现初始化，选择的 Q 仅用于解析 KF 选模。
- KalmanNet 保持作者网络结构；Split 保留 `K = P Hᵀ S` 的因子形式，不擅自增加求逆、正定投影或增益裁剪。Split 的 CPU 单序列实现通过外部适配器扩展到 GPU 批量；测试验证原始逐帧输出及隐藏状态一致。
- 原作者训练脚本的任务数据、真值初始化和损失维度不直接适用于本文；此处统一为观测初始化、位置损失和相同训练样本。适配详见 `protocol.json`，不能称为“逐项照搬作者实验成绩”。
- 主指标为二维位置 RMSE：`sqrt(mean(dx² + dy²))`，单位 m；每条独立轨迹先平均噪声重复，再对轨迹等权平均。保留数值失败，不删难例。
- 本轮是 **1 个训练种子、1000 次更新的工程跑通实验**。正式投稿对比还需增加训练种子、检查收敛及超参数预算；不因本轮高低直接下优劣结论。多模型概率和概率椭圆覆盖率不强加给不输出这些量的官方单模型网络。
- 官方网络使用 FP32 推理，指标 FP64；已有 IMM 参考的解析递推使用 FP64，此差异保留披露。

目录内 `reference_code` 是既有数据装载/指标与 IMM 实验的冻结源码快照。仅调用 `joint_qr_bench.data` 的划分与 `revision` 的因果观测/滤波入口，未调用历史非因果测试函数。

复查输入/源码完整性：`python verify.py`；重画归档图：

```bash
python report.py --runs releases/pilot_20261211/selected --output reports/redraw
# 使用本目录冻结的改进 IMM 权重重跑同一测试集（CPU，耗时较长）
python reference_code/joint_qr_bench/evaluate.py --dataset rml \
  --artifact inputs/previous --weights references/joint_qr/models/rml_seed17/weights.pt \
  --output runs/rml_joint_qr_recheck
```

本轮没有重新训练 IMM；使用既有 seed=17 的冻结权重与测试记录，与新增两个官方网络的 seed=17 一致对照。其他两个 IMM 训练种子的历史记录也保留，但不混入单种子主图。

### Split 稳定性复查

第一轮统一 `lr=1e-3` 时，Split 在 RML 第 826 次更新发生非有限梯度，CV/CT 的长序列验证也反复溢出。因此增加统一的 `lr=1e-4` 稳定性复查，不改官方网络和增益公式。两组尝试分别保存在 `runs/` 与 `runs/split_lr1e4/`，最后以**验证集**最低 RMSE 冻结到 `runs/selected/`，选择记录为 `checkpoint_selection.json`。中止记录不会删除。本轮 Split 有两个学习率候选，KalmanNet 只有一个，该预算差异与单种子限制均需在正式对比前解决。

归档重画入口中的 `--runs` 应使用 `releases/pilot_20261211/selected`；完整复跑命令会自动做上述选择。若需要再次运行选择脚本，应使用新的运行根目录，冻结结果不会原地覆盖。

## 固定 benchmark 与 IMM-KN 接口

正式保留五种对照：**Calibrated IMM、Adaptive IMM、Mismatched IMM、KalmanNet、Split-KalmanNet**。`run_classical.py` 可重新执行前三种，不依赖历史神经网络权重：

- Calibrated：训练残差估计噪声，并在验证集选择倍率与模型转移参数；冻结值在输入 `protocol.json` 内。
- Adaptive：相同初始标定，按创新统计在线调整对角 R（平滑系数 0.02、相对标定值限幅 0.1~10）。
- Mismatched：使用相同观测，但 Q、R 各乘独立 `10^U(-1,1)`，转移矩阵逐行由 Dirichlet(1) 采样；固定种子 `181000+100*i+trial`。这是**人为失配的压力测试**，不能代替正常标定基线，也不意味着学习模型自动拥有相同的失配鲁棒性。

### 替换自己的 IMM-KN

`run_candidate.py` 是独立评测接口；工厂函数 `build(checkpoint, spec, device)` 返回 `predict(observations)`，只能接收观测并输出 `(时间, 状态维数)`，不能接收测试真值。示例 `candidates/joint_qr/adapter.py` 使用现有候选权重，之后可以替换成新的 IMM-KN，五种对照均不随候选一起改动。

```bash
# 用现有候选核验入口；--limit 仅冒烟测试，报告禁止把它混入完整对比
python run_candidate.py --dataset rml --checkpoint references/joint_qr/models/rml_seed17/weights.pt \
  --output runs/smoke_candidate_rml --limit 1
# 完整候选，三个数据集分别运行；替换 --factory my_immkn:build 与权重即可
python run_candidate.py --dataset rml --factory candidates.joint_qr.adapter:build \
  --checkpoint references/joint_qr/models/rml_seed17/weights.pt --output runs/my_candidate/rml
# cvct、mujoco 同理，完成三个数据集后统一绘图
python report.py --runs releases/pilot_20261211/selected \
  --candidate-root runs/my_candidate --candidate-label IMM-KN-v2 --output reports/IMM-KN-v2
```

以后建议在 `candidates/版本名/` 保存新网络源码/配置，输出放独立运行目录。此阶段先冻结数据与指标，不继续改 IMM-KN 网络，也不修改投稿正文。`reference_code` 保留历史源码原貌，但统一入口会恢复其导入时的旧 `.cuda()` 全局补丁，避免影响后续 GPU 候选模型。

## 日常编辑与冻结边界

- 当前主入口为上级的 `benchmark.py`；原来的直接脚本入口仍可用。
- 新候选放 `candidates/版本名/`，任务适配放 `adapters/`；不修改 vendor 或 reference_code 来开发自己的方法。
- `FROZEN_SHA256.json` 核验固定源实现、输入、权重和结果；`SHA256.json` 额外记录当前工作代码检查点。
- 新归档使用 `python archive.py --name immkn_v2_seed17 --runs runs/my_candidate --reports reports/IMM-KN-v2`，不会覆盖 `pilot_20261211`。新归档的运行数据在其 `runs/` 下；原 pilot 的相对布局为历史版本，保持不变。
- 原 `candidate_jointqr:build` 继续兼容，实际实现已移入 `candidates.joint_qr.adapter:build`。测试位置改为 `tests/`。

## Lorenz-63 补充扩展

实现位于 `tasks/lorenz/`，配置为 `configs/lorenz.json`，入口为 `lorenz.py`（或上级 `benchmark.py lorenz`）。这是无量纲非线性状态估计任务：独立生成数据、传统EKF/IMM-EKF验证、官方神经网络非线性接口以及IMM-KN工厂接口；本次不训练、不将随机网络作为对比结果。详见 `tasks/lorenz/README.md`。原五类对照只在线性主任务内保持原协议，本扩展的IMM使用EKF传播。

## 提供数据的独立导入

已将FilterNet仓库实际提供的三类数据搬入 `inputs/filternet_datasets_v1/`，共14组设置。只整合数据，不整合FilterNet神经方法。原文件、来源提交、时间对齐处理和NPZ分别保存，参见 `tasks/sensor_datasets/README.md`。传统滤波验证与图表位于 `releases/provided_datasets_20261211/reports/`，入口 `python sensor_datasets.py --help`。

修复后重新跑基线时使用新目录，例如 `RUN_ROOT=runs/pilot_fullstate JOBS=2 bash run_pilot.sh`，或 `python run_matrix.py --run-root runs/fullstate_recheck --seeds 17 29 41`。旧Split权重缺少正确目标版本时，训练矩阵、选模与评测会拒绝自动复用，不会覆盖历史文件。新归档的protocol采用configs/active_training_protocol.json，原Pilot协议另存。
