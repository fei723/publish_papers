THÖR-MAGNI DARKO移动机器人平面状态估计实验
========================================
本实验不修改论文。与此前THOR行人实验分开；不混用人员轨迹或眼动眼镜IMU。

本机原始数据：/home/robotx-2/ws_tianji_sharpa/temp/dataset/THOR_MAGNI.zip
官方工具：/home/robotx-2/ws_tianji_sharpa/temp/dataset/thor-magni-tools
官方工具版本：5d8040623034e4c21526792badb7b8d93e33f0ca
本机ZIP约1.1GB，为轨迹/眼动/地图子集；不等同于官网当前包含视频的22.3GB包。
来源：https://zenodo.org/records/13865754
DARKO_Robot有7个反光标记和刚体Centroid_X/Y/Z、旋转矩阵；位置单位mm。

实验定义
--------
这是实际机器人运动轨迹上的半合成位置估计实验：官方QTM刚体中心作为参考，注入人工位置观测噪声。
本地包没有机器人轮速/里程计/IMU，眼镜IMU属于行人；本实验不能称作真实机器人多传感器融合。
也不验证双轮平衡、控制/导航闭环或机体几何中心。

冻结protocol.json后再训练/评分，沿用当前IMM-KN内部参数学习路线：
状态[x,vx,y,vy]，位置观测，CV/CT(+1)/CT(-1)/阻尼(.2)，dt=.1s。
- SC1/2：机器人静止，排除运动估计主实验。
- SC3A差速、SC3B全向。
- 120522/130522用于训练：36段、7轮有效录制。原计划8轮，其中120522_SC3B_R2没有连续20秒合格片段；不是按误差排除。
- 170522验证：18段、4轮。
- 180522主测试：16段、4轮（差速7段、全向9段）。
- 300922 SC4/5外域测试：59段、12轮，与主测试分开统计。

清洗/官方工具核验
----------------
使用官方preprocessing_header_magni解析元数据，首条SC3A文件对照官方load_csv_metadata_magni，Frame和全部机器人姿态列逐项一致。
保持刚体中心，不用可见标记均值替代。缺失位置/旋转、非正交旋转、时间缺样处断段；不插补、不平滑参考。
100Hz每10帧中全部有效才保留该bin首帧，得到10Hz序列。
0.1秒步长大于0.3m视为异常跳变并断段。所有连续20~40秒片段均使用，保留片段内部静止段。
参考速度为后向位置差分，仅用于离线训练教师/参考速度显示，推理只输入带噪位置。
完整audit、ZIP SHA256、成员CRC保存在processed/records.json。

训练与对照
----------
Full/Mix使用17、29、41三个训练种子；Cov/Frame控制仅seed17。
每头1200更新，窗口10；Frame窗口1。mu使用既有单步网络，不更改架构。
Q/P/S/mu仍学习解析教师内部量，按验证内部参数损失选择权重；没有根据测试状态误差调参。
训练sigma=5cm；标称R=(5cm)^2 I。
传统IMM的Q来自训练残差，Q缩放[.1,1,10]及自转移概率[.8,.95,.995]只在验证集选。
Adaptive IMM按新息协方差匹配更新对角R，平滑系数.98/.02、限幅.1~10倍标称R；Q固定。
测试sigma=2/5/10cm，每段三次观测噪声重复；全部方法观测严格相同，实际测试sigma不传给滤波器。
CPU标量因果递归，网络FP32、滤波代数FP64；不使用曾发现算术敏感性的神经批量递归。
仅观测初始化、初始速度0，评价排除前2帧。失败定义非有限结果或峰值误差>1000m，不静默丢弃。

统计与图
--------
噪声和训练种子在片段内先平均，再对录制内片段平均，最后录制等权。
主测试SC3整体均值、差速/全向和SC4A/4B/5分别报告。外域汇总只作附加描述，不混入主测试均值。
每个测试域只包含一个留出日期，不能将片段或噪声重复当独立跨日期重复，也不能宣称跨机器人泛化。
没有瞬时CV/CT真值；BODY_ROLES是驱动/任务类别，不能作瞬时模型概率分类标签。

robot_tracking_SC3A/B：预定首条合格留出轨迹及平面误差；淡线原始误差，粗线0.5s移动平均，统计不平滑。
robot_tracking_SC4A/B/5：外域各场景首条合格轨迹；不按效果挑选。
robot_error_distribution：SC3A/B片段RMSE风琴图，散点不是独立录制。
robot_noise_sensitivity：录制平衡均值对噪声敏感性。
robot_ablation：主测试、统一seed17、相对校准IMM的RMSE；1以下表示改善。
robot_model_weights：首条差速测试的参考速度与模型权重，仅定性诊断。
配色沿用原论文：Full蓝、校准IMM橙、自适应紫、Mix青、参考绿、观测灰；PNG300DPI+PDF。

复现
----
Python依赖见experiments/requirements_revision.txt；原始预处理另需pandas（已列出）。
在IMM-KalmanNet目录，从归档结果重画：
  python experiments/thor_magni_robot/summarize.py --runs experiments/artifacts/thor_magni_robot_20261211/evaluation --output experiments/reports/thor_magni_robot_20261211
从归档权重复核因果性/数值：
  python experiments/thor_magni_robot/verify.py --data experiments/artifacts/thor_magni_robot_20261211/processed --runs experiments/artifacts/thor_magni_robot_20261211 --output experiments/reports/thor_magni_robot_20261211/verification.json
完整重训重测：
  MAGNI_ZIP=/path/THOR_MAGNI.zip MAGNI_TOOLS=/path/thor-magni-tools PYTHON_BIN=/path/python TRAIN_DEVICE=cuda:0 bash experiments/thor_magni_robot/run_experiment.sh
脚本默认新建runs/thor_magni_robot_reproduction，不覆盖已完成实验。
跨设备/库版本重训不保证逐位一致；准确复核本次运行应使用归档权重与输入。
