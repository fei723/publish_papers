# THÖR-MAGNI 机器人独立子集 v1

从本地THOR_MAGNI.zip的全部52份场景CSV提取DARKO_Robot刚体位姿；不是52个机器人。包括24份SC1/SC2静止参考、16份SC3遥操作录制、12份SC4/SC5自主运动录制。它们保留各自原频率（约100Hz）和完整长度。

每个recordings/*.npz包含：frame（原帧号）、time_s、position_m（刚体中心XYZ）、rotation（按官方列式顺序组装的3×3矩阵）、valid_pose。数值为float64；仅对重复帧保留首次出现，其他缺测、无效、零值及静止段均保留，由掩码区分。没有插值或平滑，没有将NaN当真实位姿。不能跨缺测或时间跳跃直接差分。

valid_pose要求有限且非零位置、有限旋转，旋转正交误差≤0.05且|det−1|≤0.05。它是与既有实验一致的质量标记，不代表额外传感器真值。

benchmark/是原有10Hz实验片段，划分、数据和参数不变。完整录制还保留了短于20秒、未进入原实验的部分。SC1/SC2只作静止参考，不能不经日期划分设计就混进训练/测试。

重新提取：`python datasets/tools/extract_magni_robots.py --zip /path/THOR_MAGNI.zip --output /tmp/magni_robot_new`。日常训练和滤波评测不需要原始ZIP、pandas或官方工具仓库。
