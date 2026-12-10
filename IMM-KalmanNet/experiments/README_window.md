# IMM-KalmanNet 连续窗口实验

此实验使用 `slash_robot_control/experiments/sim_core.py::SlashSim` 的 MuJoCo
仿真生成机动轨迹，独立保存数据、权重与评估结果，旧实验入口和权重保持可用。

## 实现

- Q/P/S 输入由 `(batch,1,features)` 改为 `(batch,L,features)`，默认 L=10，估计频率 10 Hz。
  GRU 在窗口内传播隐藏状态和梯度，在线推理保存各网络自己的最近 L 帧特征。
  每个窗口从零隐藏状态重新计算，因此这是有限窗口记忆，不是无限长状态传递或 TBPTT。
- 起始窗口重复首帧补齐；窗口只包含当前及过去特征，每条轨迹独立构造和重置。
  μ 网络仍为单帧 MLP。
- 数据先按整条轨迹划分，再构造窗口；标准化只用训练集统计量，验证集选择权重。
- 四组对照为 `frame1_global`、`window_global`、`window_local`、`window_local_rollout`。
  前两组只改变窗口长度；第三组用过去 10 个模型残差的协方差作为局部 Q 标签。
  第四组混合教师输入与学习滤波器实际运行的输入，再进行半数步数微调。
- 标签仍来自解析 IMM 教师，Q 标签在离线训练时使用仿真真值；在线滤波只接收带噪位置。
  微调是监督式特征分布适配，尚不是对轨迹误差做端到端反向传播。
- Q/P/S 输出做对称正定投影，概率使用稳定的对数似然；所有方法使用相同的前两帧带噪位置、
  零速度初始化。单帧对照也使用这些改动，因此不能把结果直接等同于旧脚本的历史指标。
  新教师在完整轨迹所有模式分支上生成标签，也不同于旧版的纯模式片段训练。

## 复现命令

以下命令在 `mythesis` 根目录执行。使用已安装 PyTorch、MuJoCo、NumPy 的环境：

```bash
cd /home/robotx-2/ws_tianji_sharpa/temp/mythesis
PY=/home/robotx-2/ws_tianji_sharpa/temp/UniLab/.venv/bin/python
EXP=code/ch4_pose_estimation/imm_kalmannet

# 已生成的数据可直接复用。重新生成时选择尚不存在的输出目录。
$PY "$EXP/generate_window_data.py" \
  --slash-root /home/robotx-2/ws_tianji_sharpa/temp/slash_robot_control \
  --output "$EXP/data/window_mujoco_new"

# 使用本次已经生成的数据；训练输出目录也须不存在。
OMP_NUM_THREADS=1 $PY "$EXP/run_window_experiment.py" \
  --data-dir "$EXP/data/window_mujoco" \
  --output output/imm_window_run2 --steps 600 --window 10 --trials 10 --device cuda:0

# 对保存的权重重新评估，数据校验和须匹配。
$PY "$EXP/run_window_experiment.py" \
  --output output/imm_window_pilot --evaluate-only --trials 10

$PY -m pytest "$EXP/test_window_imm.py" -q
```

训练集 30 条（种子 100–129），验证集 6 条（500–505），测试集 3 条（900–902），
每条 40 秒。物理仿真步长 0.002 秒，下采样至 0.1 秒；位置观测每轴加入标准差 2 cm 的
独立高斯噪声。这是模拟位置观测，尚未接入真实 SLAM、IMU 或传感器误差模型。

`--steps` 是每个网络的优化更新次数，不是遍历全体样本的 epoch 数。
训练使用指定设备，当前在线评估统一在 CPU 上运行。每种方法使用相同测试轨迹和噪声，
每条测试轨迹重复 10 次噪声采样；这仍然只有 3 条独立测试轨迹。

输出目录包含 `protocol.json`（配置及数据哈希）、四个 `.pt` 权重和 `evaluation.json`。
权重内记录各网络验证损失和最佳更新步数。评估提供位置 RMSE、峰值误差、运行时间、
模式识别率、切换延迟及未识别比例。模式标签是运动指令类别，机器人响应可能滞后。
切换延迟按连续三帧识别正确统计，须结合未识别比例阅读。
异常或超过 100 m 的误差记为失败，汇总均值只覆盖成功运行，必须同时报告失败数。

本次 `output/imm_window_pilot` 为单一训练随机种子、600 次更新的初步对照，不能作为最终论文结论。
旧模型和新窗口权重格式不同，应使用 `window_imm.load_bundle` 与 `filter_imm` 加载运行新模型。

## 本次运行结果

| 方法 | 平均位置 RMSE / cm | 平均轨迹峰值误差 / cm |
| --- | ---: | ---: |
| 原始观测 | 2.815 | 6.900 |
| 解析 IMM，标称参数 | 2.035 | 8.443 |
| 解析 IMM，随机失配参数 | 3.039 | 11.165 |
| 单帧、全局 Q | 3.129 | 8.687 |
| 10 帧、全局 Q | 2.763 | 8.175 |
| 10 帧、局部 Q | 2.082 | 9.542 |
| 10 帧、局部 Q、实际滤波特征微调 | 3.409 | 26.470 |

各方法均完成 30 次评估，按上述失败标准计数均为零。连续窗口相对新单帧基线改善约 11.7%，
局部 Q 进一步改善平均 RMSE，但尚未超过标称解析 IMM，峰值误差也更大。
实际滤波特征微调显著恶化，不能视为有效改进。教师目标与学习滤波器的当前分支状态不完全一致、
Q/P/S 分别拟合缺乏联合约束，是后续需要验证的原因，当前结果没有证明具体原因。
下一步应在验证集上研究协方差结构约束和闭环轨迹损失，并保留新的独立测试轨迹作最终评估，
不能反复依据本测试集调参。比较图见输出目录 `comparison.png`。
