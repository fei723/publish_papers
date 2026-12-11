# 四组核心实验与适配说明

版本 `core_matrix_v1`，2026-12-11。本次完成数据配置、任务适配、最小训练与验证；**不是四组正式训练后的性能排名**。论文与旧结果未覆盖。入口均从 `IMM-KalmanNet/experiments` 运行；相对输出路径以 `comparison_suite/` 为基准，推荐绝对路径。

## 1. 四组证据与数据划分

| 组别 | 任务 | 训练 / 验证 / 主测试 | 补充条件 | 输入与参考 |
|---|---|---|---|---|
| Exp 1 | CV/CT 切换 | 20 / 8 / 50 条，每条2500帧 | 已知模式的切换诊断、内部消融 | 合成状态真值＋人工位置噪声 |
| Exp 2 | THÖR-MAGNI 移动机器人 | 36 / 18 / 16 段，10Hz | 59段自主运动外域测试；两种/多种运动分层 | 官方 DARKO_Robot 动捕刚体中心＋人工位置噪声 |
| Exp 3 | Slash MuJoCo 平面运动 | 30 / 6 / 30 条，10Hz | 测试每轨迹3次噪声重复 | 仿真位置＋人工位置噪声；速度为后向位置差分 |
| Exp 4 | NCLT GPS＋轮速/IMU | 22 / 2 / 3 个日期，1Hz | 自然缺测；10/20/30s额外GPS遮挡；同日期RTK配对输入 | 真实传感器；提供的SLAM参考轨迹，不将RTK输入当独立真值 |

固定对照：Calibrated IMM、Adaptive IMM、Mismatched IMM、KalmanNet、Split-KalmanNet、普通 EnsKNets。候选为新版结构化 IMM-KN。NCLT另加单模型EKF和DR，IMM三种方法在该任务记为IMM-EKF变体。

原六头IMM-KN与先前CV/CT三种子结果仍保留于原目录，本协议不把旧权重伪装为NCLT或新四任务的训练结果。旧 `run.py`、`run_ensknets.py` 的试跑入口继续可用；本矩阵统一使用 `core` / `core-batch`，不可混合不同协议的分数。

## 2. THÖR-MAGNI 的“两种到多种运动”

两层展示，避免把驱动方式与瞬时运动模型混淆：

1. **采集条件**：训练包括差速遥操作20段、全向遥操作16段；验证各9段；主测试差速7段、全向9段。外域59段来自自主运动条件。
2. **轨迹内运动复杂度**：按参考轨迹离线诊断静止、直行、转弯的持续片段。当前主测试有2段“直行＋转弯”、14段“静止＋直行＋转弯”。这能够展示两类到三类运动的组合，不需要生成假的CV/CT标签。

诊断用0.5s后向位移窗口计算速度/航向变化；速度<0.08m/s为静止，否则航向变化率>0.20rad/s为转弯；各段持续至少0.5s。阈值在配置中固定，**仅作事后分层，不参与滤波、训练监督或轨迹筛选**。全部原有片段包括静止段均保留，不按某方法成绩选数据。标签是参考轨迹的启发式诊断，不是官方运动模式真值。

划分按原日期和记录：训练120522/130522，验证170522，主测试180522；外域300922的SC4/SC5单列。片段先在记录内平均，再对记录等权；不能把同一记录切出的片段当成独立采集。速度是派生参考，不是原生轮速测量。

## 3. 状态、控制输入与缺测适配

CV/CT、MAGNI、MuJoCo共享四维状态 `[x,vx,y,vy]` 和二维位置观测。模型组分别是2个CV/CT假设、4个CV/CT+/CT-/阻尼假设、原Slash四假设。

NCLT沿用已有输入协议：六维状态 `[N,E,vN,vE,heading,omega]`，二维GPS位置；`controls[k]` 描述进入第k行的时间区间，含左右轮速、测得的绝对航向和角速度。三个假设为轮速尺度0.9/1.0/1.1；它们是输入模型假设，不解释成CV/CT运动模式。

对各假设，以 `v = scale*(wheel_left+wheel_right)/2` 得到 `vN=v*cos(heading)`、`vE=v*sin(heading)`；一步状态传播是位置加位移，速度/航向/角速度由当前控制输入赋值。1Hz下该映射对状态的精确雅可比是 `diag(1,1,0,0,0,0)`，非线性来自已测航向的三角函数。**不是用雅可比乘状态冒充非线性传播，也不是原始加速度/陀螺机械化。**所有方法使用同一个传播及可用传感器。

- 初始化只取首个有效观测位置及可测运动信息，不读取真值初始状态；GPS/RTK比较统一采用首个两路都有效的时刻。
- GPS无效时只传播，不作伪观测更新；GRU/LSTM测量记忆保留，不把缺测填零当真实GPS。数值占位值被掩码屏蔽。
- 新版IMM-KN保持解析协方差、Joseph更新和交互混合，按历史网络学习有界Q/R/转移修正；新增控制偏置和有效掩码参数，原无控制调用保持兼容。
- KNet与Split继续调用官方增益网络，外围适配控制和缺测。Split保持其状态detach约定，使用完整状态监督；不回到旧的位置损失错误版本。
- EnsKNets保留独立专家、校正LSTM和分类LSTM。专家先训练并冻结，融合再训练；此任务适配支持状态维数变化和缺测。仅CV/CT使用真实训练模式的辅助交叉熵。MAGNI/MuJoCo/NCLT不伪造模式标签，也不报告模式分类准确率。
- 所有方法按整条轨迹/日期重置；序列内递归持续；训练随机窗口重置记忆，不宣称已经采用全记录TBPTT。

## 4. 训练与评测协议

神经方法三个种子17/29/41。默认每阶段1500更新、batch16、64帧窗口、前8帧burn-in；Ens每个专家1500次后再融合1500次，因此**总计算预算不同**，日志中分开保存。位置误差按名义观测噪声尺度归一化，其他状态按训练集尺度归一化，保留完整状态损失；不使用整条路线的位置跨度缩小跟踪误差；结构化IMM-KN增加预测NLL和调制正则；Ens在CV/CT增加0.1交叉熵。此为四任务适配协议，不是原雷达论文完全相同的损失和数据设置。

各方法使用同一轨迹、观测噪声种子和缺测掩码；验证选模只用每条前600帧的位置RMSE，MAGNI按记录等权，NCLT按日期等权。单模型KNet/Split使用验证解析KF从共同模型组中选一个名义模型。NCLT Q/R只从GPS训练日期标定；RTK敏感性沿用GPS名义参数和同一训练权重，不重新用RTK测试数据标定。

正式测试完整序列，统一排除前2帧。MAGNI/MuJoCo测试每条3次观测噪声重复，先在片段/轨迹内平均，再按记录汇总。神经指标汇报三训练种子的均值与标准差；失败次数保留，存在失败时不把成功子集均值冒充总体结果。

额外GPS遮挡在每条有效序列中点固定开始，跨方法相同，不按成绩选窗口；同时记录实际移除的有效GPS数。报告遮挡前/末端/峰值误差、下一次真实GPS时刻，以及其后60s内恢复到 `max(1m,1.1*遮挡前误差)` 并保持3个样本所需时间；未恢复记空值。RTK是同日期配对输入，不能增加独立日期数。

## 5. 命令

```bash
# 核对全部数据；不会训练或跑测试排名
python benchmark.py core audit --output /tmp/core_data_audit.json
python benchmark.py core plan --output /tmp/core_plan.json

# 全部可复现的适配检查：28基础组合＋EKF/DR＋8项缺测/RTK检查
python benchmark.py core-check --output /tmp/core_setup_check --device cuda

# 单项最小检查：只是1次更新，不是正式训练成绩
python benchmark.py core train --dataset magni --method immkn --seed 17 \
  --smoke --steps 1 --batch 2 --device cuda --output /tmp/magni_smoke

# 正式训练：四任务×四种神经方法×三个种子，共48个训练任务
# 串行执行，保留每个任务的日志、配置、权重和loss；不会接着自动跑测试
python benchmark.py core-batch --stage train --output runs/core_matrix_v1 --device cuda

# 单独运行验证，供审查后冻结协议
python benchmark.py core-batch --stage validate --output runs/core_matrix_v1 --device cpu

# 传统方法无需训练，可直接验证
python benchmark.py core-batch --stage validate \
  --methods IMM_calibrated IMM_adaptive IMM_mismatch EKF DR \
  --output runs/core_matrix_v1 --device cpu

# 只有显式执行test才使用正式测试集
python benchmark.py core-batch --stage test --output runs/core_matrix_v1 --device cpu
python benchmark.py core-batch --stage test \
  --methods IMM_calibrated IMM_adaptive IMM_mismatch EKF DR \
  --output runs/core_matrix_v1 --device cpu

# MAGNI外域测试单独保存
python benchmark.py core-batch --stage test --datasets magni --split external_test \
  --output runs/core_matrix_v1 --device cpu

# NCLT额外20s遮挡，以及同权重RTK输入
python benchmark.py core-batch --stage test --datasets nclt --outage 20 \
  --output runs/core_matrix_v1 --device cpu
python benchmark.py core-batch --stage test --datasets nclt --sensor rtk \
  --output runs/core_matrix_v1 --device cpu

# 汇总已完成结果；默认拒绝将smoke分数加入正式表格
python benchmark.py core-summary --runs runs/core_matrix_v1 --output reports/core_matrix_v1
```

`--datasets`、`--methods`、`--seeds`可以缩小队列。已有完整且配置/源码一致的运行可复用；半成品或配置不一致的目录会拒绝覆盖。SMOKE权重不能直接进入正式评测。原绘图风格和论文图像均未修改；正式数据完成后再据本协议的汇总结果出图。

## 6. 本次实际验证范围

- 四任务共28个数据集/方法组合：传统方法最小验证，神经方法一次更新＋验证，全部成功。
- NCLT实际缺测掩码、20s人工遮挡、配对RTK输入、DR及单模型EKF已通过最小检查。
- 测试包含官方网络无控制条件下的方程等价、控制索引、精确雅可比、未来数据不影响历史输出、缺测占位值不影响结果、记录级划分无交叉。
- 上述检查证明代码接口可运行，不等同于收敛、泛化或性能优势；正式48任务尚未启动。


## 7. 精简输入与独立运行包

四任务已切换到`experiments/datasets/core_v1`和相邻的`thor_magni_robot_v1/benchmark`；不再从旧大归档读取运行数据。新数据加载层只依赖NumPy，不会导入旧脚本、修改CUDA方法或加载完整.pt。300条参考状态及原有模式字段与迁移前哈希相同；划分、噪声种子和名义参数保持不变。

MAGNI另有52条完整机器人原频率位姿，约126.6万帧，含静止与短片段，供后续预处理。常规训练只需10Hz实验子集。全部原频率位姿约49MB，不强制放入复现附件。

```bash
# 在experiments目录；校验四任务实际依赖的数据
python datasets/tools/verify_core.py
# 独立导出，默认约17.7MB，含必要算法、输入和Slash生成代码
python export_minimal.py --output /tmp/immkn_minimal_new
# 可选增加完整机器人位姿
python export_minimal.py --include-full-robot --output /tmp/immkn_all_robot_new
```

导出包不包含Git历史、旧报告、权重、原始ZIP及无关数据。它包含独立入口、SHA256、来源说明和参数文件。新Slash生成器位于`simulations/slash/generate.py`，资源无损压缩；新生成版本不自动替换历史冻结数据。详见`datasets/README.md`。
