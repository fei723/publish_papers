# Exp 1 开发启动批次

本批次先复现原稿的混合概率及Q/P/S学习结构，并检查官方基线在可逆单位变换后的收敛。它不是最终投稿表，不改变原冻结结果，不自动运行测试集，也不修改论文。Joint-QR仅保留为探索参照，未替换主方法。

- 数据：固定CV/CT训练20、验证8；所有方法共享同一份完整带噪观测。
- 种子17/29/41；原结构窗口10及单帧控制分别重训，官方KalmanNet与Split各三种子。
- Q/P/S/混合目标和原网络类直接复用已归档实现；只共享缓存与增加启动/状态管理。
- 官方网络只进行由训练统计确定的可逆坐标变换，原结构、层数及增益方程不改。输出必须反变换到原单位。
- 原结构仍按内部目标验证损失选头，官方按验证位置RMSE选模。两者选择准则和训练预算尚未完全对齐，故本批次不作为正式公平排名。
- 正式性能复测需在收敛与协议核验后单独执行；不得把开发过程中的验证曲线当测试结论。

输出：`comparison_suite/runs/exp1_cvct_development_20261211/`，包含config、共享缓存、每组权重、training.json、logs和status.json；Git忽略这些运行文件。

从本目录运行 `python supervise.py` 启动整个队列。已有输出不得覆盖；复跑应先创建新的experiment ID。进程在5090上以独立会话运行，状态查看：

```bash
cat ../../comparison_suite/runs/exp1_cvct_development_20261211/status.json
```

本阶段没有NCLT神经训练、人工Outage实验或最终架构定稿。先完成原结构复现／基线收敛，再优化内部参数学习并统一正式选模与预算。

## 首轮与重试记录

v1的原结构window10／frame1三种子训练均完成。官方网络从128步直接起训出现非有限梯度／损失，完整失败记录保存在v1目录，未删除。

v2只重试官方网络，复用相同的观测缓存；使用观测标定标准差确定的统一数值尺度，并按16→32→64→128步递增序列长度。短序列起步与官方示例的训练长度接近，不改变网络结构／增益方程。该策略只解决训练启动与收敛问题，不预设测试性能改善。

v2批次为 `exp1_cvct_development_v2_20261211`；当前配置指向下述v3。各批次分开保存，不能覆盖或将其混成正式多种子报告。`validate_original.py` 对v1原结构做独立的下游验证诊断，仍不评测测试集。

不依赖PyTorch的进度入口：

```bash
python3 IMM-KalmanNet/experiments/development/exp1/status.py
```

## 状态解释

- `historical attempt` 为旧轮次，失败记录不会删除；当前轮次以config中的experiment ID为准。
- `failed` 结合FAILURE.json中的failure_step及reason读取。last_checked_step是最近一次验证记录，不是实际失败步数。
- `latest_val=nonfinite` 表示该次验证RMSE出现NaN/Inf，并非未运行验证。
- `training_finished` 只表示训练循环结束；`training_finished/validation_nonfinite` 表示结束时的验证仍非有限。
- 同时展示best_val及其步数；即使best_val有限，也必须检查其量级、完整验证轨迹表现和收敛，不能仅凭保存过权重认定基线有效。
- `convergence=not_reviewed` 提醒此批次尚未通过正式收敛验收；内部目标头训练完成也不代表下游状态估计性能达标。

## v3：修复Split损失适配错误

根因已用梯度和权重检查确认：官方Split滤波器每步detach后验，原作者以全状态SmoothL1监督。本工程改成仅位置损失后，速度只影响未来状态且计算图已截断，导致Pk速度输出行的梯度严格为0。v2 seed17的最佳检查点中，速度输出行的权重和偏置与随机初始化完全相同。短窗口位置拟合无法弥补未学习的速度校正。

v3仅对Split恢复全状态监督[x,vx,y,vy]，不改网络、Pk Hᵀ Sk增益、状态detach、初始化、数据、学习率或课程长度；验证仍用位置RMSE。原失败批次与梯度审计保留在v2目录。新增test_split_loss.py防止再次遗漏潜在速度监督。正式与KalmanNet等比较时还需重新对齐作者训练目标和完整预算，本轮不直接制作论文排名。

当前v3只跑Split的17/29/41三个种子，复用v1同一观测缓存；v2已在运行的KalmanNet任务保持其原配置完成。

## 曲线与当前训练审查

```bash
.venv/bin/python IMM-KalmanNet/experiments/development/exp1/plot_training.py
```

默认读取v1原路线、v2 KalmanNet和v3修复后Split的JSON日志，输出到本目录的 `reports/training_review_20261211/`。包含两种官方网络的训练／验证曲线、原IMM-KN窗口10及单帧的六头损失、Split修复诊断、相同前600帧的下游误差图，以及原始CSV和输入校验和。PNG 300 DPI及PDF均保存。绘图不读取测试数据，也不自动重训。

当前判断：KalmanNet暂无作废重训依据；修复后的Split可进一步延长预算检查平台期，旧RML／MuJoCo的Split必须用正确损失重训；原IMM-KN虽内部目标loss降低，完整方案下游误差仍高于标定IMM，应先排查协方差分支与学习目标的一致性。

## 协方差分支诊断

已完成冻结窗口10权重的Q/P/S八种开关组合、三种子验证，以及R下限干预，共216次轨迹运行。细节、原始JSON、校验、CSV与PNG/PDF见 [诊断报告](reports/covariance_diagnosis_20261211/DIAGNOSIS.md)。诊断未重训、未修改滤波器或论文；各开关恢复解析计算，不应当作重新训练后的正式消融。
