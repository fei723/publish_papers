# Lorenz-63 非线性补充任务（不训练）

本任务独立于 CV/CT、RML-7 和 MuJoCo，作为非线性滤波扩展。没有改动原五类固定对照、原输入、已有权重或论文。默认运行只生成数据并验证传统滤波；神经方法未训练、未排名。

## 生成协议

- 状态：三维无量纲 Lorenz-63，sigma=10、rho=28、beta=8/3；观测 h(x)=x。
- 模型时间步长 0.02，真值每步使用10个RK4子步；过程噪声在每个观测时间步积分后加一次，Q=0.001 I；观测 R=0.1 I。这里的数值是方差。
- 随机初始状态先无噪声预热500步，再采集300步。初始状态、过程噪声、观测噪声使用独立随机流。
- 默认训练128、验证32、测试64条完整轨迹，各划分及轨迹均使用独立 SeedSequence。改变其他划分的条数，不改变已有轨迹。
- 归一化的 Lorenz 模型时间不直接等同于机器人真实秒；坐标也不是以米计的位移。
- 这是自定义 RK4 生成协议。参数与问题类型参考 KalmanNet 官方 Lorenz 实验，但**不等同于复现作者的 Taylor 展开／降采样成绩**。参考：https://github.com/KalmanNet/KalmanNet_TSP/tree/main/Simulations/Lorenz_Atractor ；论文：https://arxiv.org/abs/2107.10043 。

## 传统控制组

| 名称 | 含义 |
|---|---|
| EKF_matched | 真值参数、相同积分精度和已知生成噪声的单模型参考，属于已知模型/噪声条件 |
| IMM_EKF_calibrated | 从训练真值残差及观测残差标定 Q/R；滤波使用单步RK4，rho假设为26、28、30 |
| IMM_EKF_adaptive | 在相同标定之上，按创新统计在线调整对角R |
| IMM_EKF_mismatched | 相同观测，按固定种子扰动Q/R倍率与模型转移矩阵，作为压力测试 |

rho假设代表参数不确定性，**不是人为给蝴蝶两翼标注运动模式**。标准任务没有离散模式真值，不输出模式准确率。生成数据含真实rho=28，对照的模型假设列表是事先指定的，未用测试结果选择。

EKF使用离散RK4映射的完整雅可比，包含各阶段对状态的依赖。协方差采用Joseph更新；IMM包含交互混合、模型内EKF更新、创新似然与概率融合。R自适应和失配规则在本任务代码/配置明确记录，不能把其结果与原线性任务的结果直接拼成一张位置精度表。

所有方法从第一帧有噪观测初始化，不输入真实初始状态；指标排除前两帧。主指标为三维状态 RMSE=sqrt(mean(dx²+dy²+dz²))，同时输出分轴RMSE和每坐标MSE；单位无量纲。先逐轨迹计算，再等权平均，保留失败计数。

## 命令

在 `experiments/` 目录执行；相对参数路径以 `comparison_suite/` 为基准：

```bash
# 已生成数据的完整性及划分检查
python benchmark.py lorenz verify
# 在新目录重新生成一份（不覆盖已有输入）
python benchmark.py lorenz generate --data runs/lorenz_reproduced_data
# 使用已生成输入运行传统对照，不训练
python benchmark.py lorenz evaluate --output runs/lorenz_classical_recheck
python benchmark.py lorenz plot --output runs/lorenz_classical_recheck
# 一条命令生成（不存在时）、评测和绘图；输出目录必须是新的
python benchmark.py lorenz smoke --output runs/lorenz_new_smoke
```

默认数据位于 `inputs/lorenz_v1/`。冻结的工程验证结果、三维轨迹及误差诊断图位于 `releases/lorenz_extension_20261211/reports/`。PNG 300 DPI，另存PDF。该图用于确认数据与闭环递推实现，不是神经方法性能结论。

## 神经接口（有权重以后才评测）

- `LorenzKalmanNet` 调用未改动的官方网络，将模型函数替换为可微RK4；不使用线性任务的位置平移归一化。
- `LorenzSplitKalmanNet` 保留官方双分支与 P Hᵀ S 增益，传播改为非线性RK4；当前观测为恒等线性映射，观测雅可比为I，观测线性化残差为0。
- 新网络每条轨迹重置隐藏状态，第一次更新只使用当前/过去观测；CPU/CUDA冒烟检查没有优化器更新。
- 旧线性任务的权重不适用于此任务。将来提供的检查点应为 `{'task':'lorenz63_v1', 'method':'knet'或'split', 'state':state_dict}`，使用Tensor/基础类型保存；runner会拒绝错误任务或方法。

```bash
python benchmark.py lorenz evaluate --method knet \
  --weights runs/lorenz_trained_knet.pt --output runs/lorenz_knet_evaluation
```

IMM-KN仍通过 `--method candidate --factory package:build --weights ...` 独立接入。工厂签名仍为 `build(checkpoint, spec, device)`，返回 `predict(observations)`；本任务提供 `LorenzSpec`，含标定q/r、转移矩阵、各模型参数、`f(x,model,jacobian)`、`h(x)`，不包含测试真值。候选必须支持非线性传播和三维状态，现有线性 Joint-QR 权重不会自动转换。本次不改IMM-KN架构，也不训练Lorenz网络。
