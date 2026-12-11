# EnsKNets baseline

统一注册 ID：`ensknets`。参考 Mari & Snidaro, Information Fusion 127 (2026), 103777，DOI: 10.1016/j.inffus.2025.103777。本仓库为独立复现和任务适配，不是作者官方代码；采用普通 EnsKNets，不含 AttEnsKNets 注意力分支。

## 方法与监督条件

每个名义运动模型绑定一个 GRU 增益专家，专家保持独立滤波状态。冻结训练后的专家后，用两层 LSTM 分别预测专家状态校正量和融合权重，凸组合得到最终状态。没有 IMM 状态交互，也不把全局融合状态广播回专家。

与其他方法共享完整轨迹划分、名义模型组、Q/R、输入观测和初始化。前两帧使用观测位置和零速度；协方差为原始单位 I；统一可逆尺度和首观测位置平移。专家采用完整状态 MSE；融合采用训练集均匀专家误差归一化的状态 MSE。CV/CT 额外使用训练模式交叉熵（权重0.1）；MuJoCo 没有模式真值，仅用状态监督训练融合，不构造伪标签、不报告模式准确率。MuJoCo 应写作无模式标签的任务适配，不能宣称和原论文多任务损失完全相同。

默认专家各1500次更新、融合1500次；AdamW，专家学习率1e-4、融合5e-4；batch16；序列长度16→32→64→128。按验证集前600帧位置RMSE选模，逐轨迹独立重置状态；完整序列评测保留循环记忆。总训练预算与原两版IMM-KN尚未完全匹配，不能称为最终公平排名。缺测掩码和NCLT非线性传播尚未接入。

## 命令

以下在 `IMM-KalmanNet/experiments` 下运行。路径参数相对于 `comparison_suite`，可使用绝对路径。新输出目录不得覆盖已有训练；验证/测试拒绝覆盖同名JSON。

```bash
# 先查看入口；不会训练或使用测试集
python benchmark.py ensknets --help

# 三种子分别运行（各自运行一次），dataset可换成mujoco
python benchmark.py ensknets train --dataset cvct --seed 17 --device cuda
python benchmark.py ensknets train --dataset cvct --seed 29 --device cuda
python benchmark.py ensknets train --dataset cvct --seed 41 --device cuda

# 独立验证；不会自动触发测试
python benchmark.py ensknets validate --dataset cvct --seed 17

# 冻结协议后明确调用测试；与现有benchmark共享81000+100*i+trial观测种子
python benchmark.py ensknets evaluate --dataset cvct --seed 17
```

默认输出：`comparison_suite/runs/ensknets/<dataset>_ensknets_seed<seed>/`。包括专家权重、融合权重、protocol、loss与验证历史、选模信息、时延、逐轨迹结果和示例NPZ。`report.py --runs <root>` 可以读取该root下的`<dataset>_ensknets_seed17/evaluation.json`，保持原有绘图样式；缺少其他方法时沿用原报告的输入规则。

## 已有结果与复用

已完成CV/CT三种子开发验证的权重与结果位于：
`experiments/development/ensknets_cvct/reports/completed_comparison_20261211/`。
完整2500帧位置RMSE为 **10.5444 ± 0.0155 m**。这是验证结果，不是50条测试结果；归档不改动。

可直接加载这些旧适配权重进行统一验证，无需重训。例如在`experiments`目录：

```bash
python benchmark.py ensknets validate --dataset cvct --seed 17 --device cpu \
  --checkpoint-dir ../development/ensknets_cvct/reports/completed_comparison_20261211/seed17 \
  --output-root /tmp/ensknets_validation
```

新的统一训练入口不依赖旧的开发缓存，也不含IMM教师标签。其CV/CT训练及验证观测种子21000/31000与归档开发缓存一致；正式测试必须显式运行。MuJoCo目前只完成接口与短训练检查，不能提前写入性能结论。RML-7当前为5维状态/4维观测，不能使用这份4维/2维专家；NCLT非线性任务也暂不支持，均须单独适配后才能加入结果表。

## 四核心任务的新入口

最新CV/CT、MAGNI、MuJoCo、NCLT的状态维数、控制和缺测适配已统一在`core`入口完成，见[四组实验说明](CORE_EXPERIMENTS.md)。上文`run_ensknets.py`和旧权重属于原开发协议；RML-7仍是储备数据，不能将新旧协议的分数直接合表。
