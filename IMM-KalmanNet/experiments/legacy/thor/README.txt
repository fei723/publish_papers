THOR真实行人轨迹的半合成位置估计先导实验
======================================
本实验未修改论文，未替换先前实验及架构图。原始3D marker文件不变；使用官方下载且MD5验证的6D头盔刚体中心，避免可见marker均值漂移。
来源：https://zenodo.org/records/3382145

协议：protocol.json在训练/测试之前固定。
- 4/2/2轮录制分别用于训练/验证/测试，得到26/13/32段20~40s片段。
- 100Hz降至10Hz，mm转m；缺失/高残差/异常跳变处断段，不插补。
- 三个完整网络训练种子17/29/41；单帧控制种子17。延续当前论文内部参数学习路线，没有另换状态预测网络。
- 训练sigma=5cm；测试sigma=2/5/10cm，每档三次噪声重复。各方法使用完全相同的观测，敏感性测试仍保持标称R=(5cm)^2 I。
- 实际推理只输入位置观测；不输入参考速度/类别。CPU标量因果递归，禁止替换成未经核验的神经批量递归。
- 结果按片段内噪声/训练种子平均→人物录制内平均→录制内人物平均→两轮测试录制平均。重复噪声、片段和训练种子不等于独立录制。
- Mix/Full均有3个训练种子；Cov/Frame控制仅seed17，消融图统一比较seed17。
- 仅2轮测试录制，同一人员可能出现在不同录制；不宣称跨人员泛化或统计显著性。

依赖：Python + experiments/requirements_revision.txt，另外pip install requests用于下载。
完整重跑（默认GPU训练；Mac可TRAIN_DEVICE=cpu）：
  PYTHON_BIN=/absolute/path/to/python TRAIN_DEVICE=cuda:0 bash experiments/thor/run_experiment.sh
脚本默认新建experiments/runs/thor_reproduction，不覆盖本次已存结果。
GPU重新训练存在跨硬件/版本数值差异；精确检查本次结果应使用归档权重，而非假设重训逐位相同。

本次归档：experiments/artifacts/thor_pilot_20261210/
包含processed输入、models、calibration.json、evaluation逐次结果、源码快照、来源哈希。
报告/出版图：experiments/reports/thor_pilot_20261210/，PNG300DPI+矢量PDF。
只从已存结果重新绘图（在IMM-KalmanNet目录）：
  python experiments/thor/summarize.py --runs experiments/artifacts/thor_pilot_20261210/evaluation --output experiments/reports/thor_pilot_20261210
因果/复现检查：
  python experiments/thor/verify.py --data experiments/artifacts/thor_pilot_20261210/processed --calibration experiments/artifacts/thor_pilot_20261210/calibration.json --checkpoint experiments/artifacts/thor_pilot_20261210/models/window_seed17/weights.pt --evaluation experiments/artifacts/thor_pilot_20261210/evaluation --output experiments/reports/thor_pilot_20261210/verification.json

图注及解读：
1. thor_tracking：THOR预定首条留出轨迹的平面位置估计与误差时序；粗线为0.5s移动平均，统计使用未平滑误差。说明滤波降低了原始观测抖动，不能凭此单条轨迹宣称整体最优。
2. thor_error_distribution：不同观测噪声下32段留出轨迹的RMSE分布；每个点为片段内重复试验均值，并非独立参与者。
3. thor_noise_sensitivity：不同噪声条件下录制平衡平面位置RMSE。完整网络未优于校准IMM，噪声增加时性能退化更明显。
4. thor_ablation：同训练种子下Mix/Cov/Frame/Full消融。仅作当前固定协议下诊断，不据测试集重新选择超参数。
5. thor_model_weights：参考速度与两种学习配置的模型权重。THOR无官方CV/CT/阻尼标签，头盔朝向不等于运动方向，权重不作为运动识别准确率。

方法诊断：完整网络有效R被投影修正的比例在2/5/10cm时约13.5%/27.5%/46.6%；与噪声敏感性同时报告，是协方差分支一致性需进一步研究的线索，不构成单独因果证明。不要为了改善当前留出结果反复调参；后续研究应使用新验证设计。
