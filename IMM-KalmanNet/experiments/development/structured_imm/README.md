# CV/CT 结构化 IMM-KN 开发训练

这是原六头教师监督方案诊断后的独立候选，不覆盖原 IMM-KN，也不修改论文。仍属于 Exp1 合成切换实验开发阶段。

## 实现与训练协议

模型：`comparison_suite/candidates/structured_imm/`。GRU隐藏维48，当前Pi/Q/R由截至t-1的隐藏状态预测；本拍量测更新后，才把新息/校正等写入下一拍记忆。P、S、K和模式后验保持解析递推。Q/R用有界正比例参数化，R跨模型共享。零调制初始化可恢复标定IMM。

同一份原缓存：20条训练、8条验证，训练种子17/29/41。三个候选noise、transition、joint，共9个训练任务。固定名义F/H/Q/R/Pi与原开发基准一致，不重新选择物理模型或修改噪声。监督只读取训练参考状态，在线只读量测及历史滤波统计。

每个任务600次更新，batch16；损失段32→64→128帧，前16帧作为递推预热。每个随机窗口开始使用前两帧带噪量测初始化，窗口内GRU持续记忆与完整反向传播；推理对完整轨迹持续递推，二者长度差异需用完整验证检查。初版没有跨随机窗口承接状态，也不宣称完成长时训练。

目标：位置MSE + 0.1×按训练速度尺度归一化的速度MSE + 0.01×预测混合NLL + 0.001×调制正则。状态与量测按名义量测标准差作同一可逆变换。固定先验是必要输入，不能宣传“无需任何Q/R/转移先验”。

每50步记录训练区间平均loss和全部8条验证轨迹前600帧的平均位置RMSE；按后者选择**整体**权重。若训练无益，step0初始解析IMM权重仍可被选中，不能人为排除。之后对所选权重检查全部8×2500帧的有限性、RMSE、后验协方差正定性与NEES；测试集不参与。训练预算结束不等同于收敛。

## 命令（仓库根目录）

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python IMM-KalmanNet/experiments/development/structured_imm/supervise.py
python3 IMM-KalmanNet/experiments/development/structured_imm/status.py
```

监督器按序使用GPU训练9个任务，避免小矩阵并行争用；每任务结束后CPU FP64做完整验证。已有run目录不会覆盖，也不会自动恢复不完整优化器。重开批次须更改config中的experiment ID；保留旧目录证据。

结果：`comparison_suite/runs/exp1_cvct_structured_v1_20261211/`；含配置、源码/缓存SHA、日志、每任务loss/验证记录和最佳权重。`plots/training_curves.png`（300DPI）/PDF每约30秒更新，原CSV风格图不改动。

该run目录被Git忽略；审查后另行归档有限的验证结果与权重，不能把正在写入的日志当作冻结发布。

## 校验

`comparison_suite/tests/test_structured_imm.py` 检查解析等价、状态/GRU连续性、时序因果、梯度、SPD与概率约束。另有GPU真实反向传播与完整验证冒烟。只有CPU结构测试通过不能宣称GPU训练或估计精度达标。

## 区别及边界

保留IMM交互及可追踪的协方差，与“多KalmanNet直接学K + Transformer输出最终模式概率”不同；学习量是时序转移先验和噪声修正，模式后验仍结合本拍新息似然。网络为轻量GRU，不因追求区别而引入Transformer。模型概率是否有运动学意义、协方差是否校准、性能是否优于基线均须实验；不声称结构组合本身已构成首创。
