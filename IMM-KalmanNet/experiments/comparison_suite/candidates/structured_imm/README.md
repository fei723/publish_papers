# Structured IMM-KN candidate（探索版本）

保留原 IMM 交互、预测协方差、Joseph 后验协方差及高斯似然更新；取消独立 Q/P/S/μ 教师回归。模型内部的因果 GRU 持续记忆每模型的新息、校正量及历史状态变化，预测**下一步**使用的参数。

- `Q_i,t = exp(bq*tanh(a_i,t)) Q_i,0`：每模型一个正比例系数。
- `R_t = L_R0 diag(exp(br*tanh(b_t))) L_R0^T`：所有模型共享一个传感器 R。
- `Pi_t = row_softmax(log(Pi0) + bounded_delta_t)`：保留正概率与行和为 1。
- `P^- = A P_mix A^T + Q`，`S = H P^- H^T + R`，K 用 Cholesky solve 计算。
- 网络头零初始化，初始行为恢复解析 IMM；原始矩阵尺度采用可逆统一变换，原单位初始 P=I。
- 状态混合与分支差异协方差项完整保留；融合协方差包含分支均值差异。正定参数化只保证数值结构，不保证统计校准。
- `step()` 不使用真值；当前 y 只在当前滤波更新中进入，随后更新 GRU，参数头已在处理 y 前完成。实际协方差仍可通过本拍创新概率进行贝叶斯加权。
- `rollout()` 内不 detach；`detach_state()` 用于截断梯度但保留数值记忆。每条独立轨迹重置。

第一版仅支持**共享状态空间、共享线性观测矩阵的线性模型集合**。不将 NCLT 非线性传播错误替换为固定 Jacobian 乘状态。EKF 扩展需要另外实现，当前未宣称完成。

## 训练与对照

启动与诊断在 `experiments/development/structured_imm/`，仍为论文 Exp1 的开发工作，不是 Exp2 真实轨迹实验。共享原 CV/CT 20/8 数据，测试50不参与开发。原论文、官方网络、历史实现和旧结果均保留。

三个候选：noise（仅Q/R）、transition（仅Pi）、joint（同时学习）。共享时序编码器的不同输出头；主要目标为按尺度归一化的位置/速度递推误差，辅以预测混合NLL和小调制正则。整体按验证位置RMSE选模；不使用固定转移矩阵生成的模式伪标签。

候选接口：`candidates.structured_imm.adapter:build`，可供统一benchmark显式加载。训练检查点保留网络配置和名义矩阵，接口会拒绝不匹配的Spec。**开发阶段不自动运行test入口**。
