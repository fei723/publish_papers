# CV/CT 训练曲线审查（开发验证）

运行：`.venv/bin/python IMM-KalmanNet/experiments/development/exp1/plot_training.py`

- `01_official_loss_validation`：KalmanNet 与修复后的 Split。每种独立损失坐标，右栏统一用每条验证轨迹前 600 帧的位置 RMSE；星号为所选权重。
- `02_immkn_window10_heads`、`02_immkn_window1_heads`：原 IMM-KN 六个子网络的教师目标 MSE，实线训练、虚线验证。μ 网络均使用单帧输入。
- `03_split_repair_diagnostic`：保留旧错误损失造成的发散，× 为 NaN/Inf，不是缺失记录；修复前曲线不参与有效基线。
- `04_downstream_validation_diagnostic`：同样的 8 条验证轨迹、前 600 帧，展示子网络损失之外的实际滤波效果。误差棒仅为 3 个训练种子标准差，不代表轨迹置信区间；确定性方法仅一根固定柱。

## 如何判断是否重训

1. 旧位置损失训练的 Split 权重作废，不能恢复训练后当作干净复现。CV/CT 已从头修复重训三种子；旧 RML/MuJoCo 的 Split 尚需重训。
2. 当前 Split 三种子最佳点都在 1500 步预算末端，仍有下降趋势。可按相同验证规则延长训练核查，不等同于必须从头再训。
3. KalmanNet 已有中后期最优点，当前曲线有限且较稳定，暂无证据要求作废重训。
4. IMM-KN 教师目标 loss 下降并不保证滤波性能改善；当前完整窗口方案的下游误差高于标定 IMM。应先检查协方差预测和接入方式、教师目标与最终估计目标的一致性，避免只加轮数。

## 阅读限制

每 100 步仅记录一个训练批次 loss，未平滑，也不是 epoch 平均。序列长度在 300/600/1000 步后增大，阶段间 loss 波动不直接等于退化。不同模型 loss 定义和归一化不同，禁止直接比较绝对值。当前不含测试集成绩，选模协议尚未统一冻结。传统 IMM 没有神经训练 loss，因此只展示下游误差。

PNG 为 300 DPI，PDF 为矢量。Linux 缺少宋体/Times New Roman 时使用 Noto Serif CJK SC/Tinos；实际选择写在 summary.json。原始点、源文件校验和分别保存于 logged_curves.csv 和 summary.json。论文及原有结果图均未修改。
