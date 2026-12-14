# IMM-KN v2.1 结构试验

从 comparison_suite 目录运行，使用本机项目虚拟环境。每次指定空目录，保留旧模型。

```bash
python=../../../.venv/bin/python
root="$HOME/ws_tianji_sharpa/output/v21_$(date +%Y%m%d_%H%M%S)"
"$python" -m unittest candidates.immkn_v21.test_model
bash candidates/immkn_v21/matrix.sh "$root" && bash candidates/immkn_v21/extra.sh "$root"
"$python" -m candidates.immkn_v21.report "$root"
"$python" -m candidates.immkn_v21.plot "$root"
```

## 滤波与训练

保留解析交互、协方差传播、高斯似然与 Joseph 更新。24 维 GRU 读取上一有效帧的归一化新息及平方、各分支 NIS、后验概率、基础 R 对角线相对标定值的对数。缺测帧只传播状态和模式先验，冻结 GRU 与基础 R。网络 FP32，滤波 FP64。CPU 单线程分进程并行。

- cal 和 adaptive 用原标定参数及原自适应规则。r 以固定 R 为基准，res 以 Adaptive IMM 的 R 为基准，两者仅学习 R 的对角合同变换。qr 再增加 Q 的标量缩放。mix 只修正转移矩阵，保留解析自适应 R。full 启用三项。
- D 的对角元素取 exp(tanh(z))，R = D R_base D。Q 乘 exp(2 tanh(z))。每行转移概率按 softmax(log Π + 2 tanh(z)) 更新。零输出初始化精确恢复对应基线，本次没有教师蒸馏。
- Adam 学习率 0.003，批量 12，片段 64 帧，前 8 帧不计损失，位置均方误差除以标定 R 的迹。固定 300 次更新，在 0、100、200、300 步按验证记录等权位置 RMSE 选模。full、res 各 17/29/41 三种子，r、qr、mix 在 cvct、speed、heading 各跑种子 17。共 57 个任务。
- CV/CT 用 20/8/50 条，训练观测冻结，验证前 600 帧，测试全长，观测种子分别为 21000+i、31000+i、81000+100i。NCLT 使用 GPS 和轮速、外部航向及角速度，22/2/3 个日期，验证和测试全长。每条记录跳过前两帧，先计算二维欧氏误差的 RMSE，再等权平均。tracks.npz 中 p 和 u 从索引 2 起。
- 本轮是小预算探索，原 v2 的蒸馏、数据增广和训练预算不同。测试集已查看，不能据此宣称盲测优势。

## NCLT 模型组

原六维传播矩阵只保留位置，GPS 也只读位置，故可精确递推二维边缘分布。未估计独立航向状态。所有新标定组保留原 Q 的位置块、R、转移先验。控制量取当前到达区间，按 1 s 时间步。

speed 沿用原轮速倍率 0.9/1/1.1。其余配置均只在训练日期拟合机体坐标系下的复数平面位移 Δp = exp(iθ) v (c₀ + c₁ ω)，使用普通最小二乘，测试时只输入轮速均值、航向和角速度。该经验校正不等同于硬件外参标定。

- corrected 对拟合位移仍使用原轮速倍率。
- heading 对拟合位移分别旋转 −0.1、0、0.1 rad。
- single 保留三个同分布副本，对应单模型运动预测，模式权重没有物理含义。
- noise 保留同一均值，分支 Q 倍率分别为 0.1、0.5、2.4，均匀先验平均为 1。

分支真实标签未知。诊断时需检查分支塌缩及缺测分段误差。新标定对照仅在本目录内部有效，旧 KalmanNet 等未同步更新运动先验。

## 第二轮长程对照与原始 NCLT 实验

从 comparison_suite 运行。原始传感器实验独立运行，不改动原始文件或旧 1 Hz 数据。

```bash
root="$HOME/ws_tianji_sharpa/output/v21_long_$(date +%Y%m%d_%H%M%S)"
raw="$HOME/ws_tianji_sharpa/temp/dataset/NCTL"
p=../../../.venv/bin/python
"$p" -m unittest candidates.immkn_v21.test_model candidates.immkn_v21.test_raw
bash candidates/immkn_v21/raw.sh "$raw" "$root"
bash candidates/immkn_v21/long.sh "$root"
bash candidates/immkn_v21/old.sh "$root"
"$p" -m candidates.immkn_v21.long_report "$root"
```

- CV/CT 与旧 NCLT corrected 继续使用上一节的记录与观测。每种子同一微调采样序列，批量 12，64 帧，预热 8 帧，1000 步余弦衰减，每 200 步验证。v2.1、KalmanNet、Split 先用解析标定 IMM 的位置输出做 100 步蒸馏，原 v2 直接读取 Mac 归档中的内部量蒸馏权重。因此微调次数相同，预训练目标与成本有别。KL 版本增加 0.25 倍各行转移分布相对先验的前向 KL 均值。真实模式标签只在 CV/CT 评分时读取。
- Split 使用官方网络。warm 先按标称位置噪声标准差归一化，再将两输出层初始化为 CV 稳态预测协方差和新息协方差逆，随后交替训练，推理时不限制增益。保留随机初始化 split 与仅尺度归一化 scaled 的发散记录。重试单个诊断用 `$p -m candidates.immkn_v21.long "$root" cvct split 17` 或将 split 改为 scaled。请指定未运行过的任务目录。
- 原始数据读取 2012-01-08 和 2013-04-05 的 sen.tar.gz、groundtruth CSV。使用 wheels、ms25_euler、ms25 的 z 轴角速度及 gps。前向零阶保持到 50 Hz 积分，1 Hz 更新只用刚结束的一秒内最新的有效 GPS（fix 模式至少 3），缺测不复用。地理投影沿用本地 FilterNet 半径及原点，平移只用训练时段残差中位数标定。未按测试真值裁剪离群观测。参考位置插值用于标定和评价。坐标为北、东，单位 m。
- 原始数据方案一用 2012-01-08 全日标定，2013-04-05 全程评价。低速定义为每秒内平均绝对车速小于 0.1 m/s；其余片段按平均绝对角速度是否达到 10 度/s 划分转弯与低转率。该分段仅提供工况代理，不能视作真实模式标签。各工况分别拟合复数位移系数和残差协方差。regime 直接按观测工况选模型，imm 用频数标定转移矩阵并由 GPS 似然更新概率，gated 还按工况对先验乘 0.90 或 0.05 后归一化。robust 和两个 IMM 共用 Huber 型权重 min(1,2.5/标准化新息范数)，R 除以权重。该规则不能消除相关漂移。
- 轨迹平滑基于已选的工况序列，无未来输入的在线权重随后冻结。RTS 条件于这些权重求解加权二次目标，等价于最小化全部有效 GPS 残差和相邻帧位移残差的协方差加权平方和。初始点为首个 GPS，初始协方差为 R。它不求解未知模式序列的全局最优，也不能保证参考误差单调下降。lag.csv 各行分别允许读取未来 L 秒，末端截断。只可对照同一条轨迹上的在线与离线差异。
- 方案二将 2012-01-08 前 75% 用于标定和神经训练，验证段取余下部分的首个有效观测起至尾部。测试 2013-04-05。采用前两帧预热和单位初始协方差，重新标定三组运动先验及 R，GRU 从零残差开始训练 1000 步，无额外蒸馏。initial 是该协议匹配的解析鲁棒 IMM。raw_train 逐帧核对验证段初始输出是否复现独立 NumPy IMM。该表不能与全日标定或旧数据直接排名。
- 上述原始日期已出现在旧版 22/2/3 划分。此处只有一个测试日期。样本标准差表示训练随机性，不代表跨日期泛化误差。评测全程不分段重置，当前训练仍采用短片段。

### 事后诊断与固定 Q 重训

diagnose.py 使用固定模型权重。reset_missing 在失观帧将网络的残差输出暂时归零，保留 GRU 历史。no_q、no_r、no_pi 分别在全部帧关闭对应修正。全部结果只作机制诊断。后续 fixedq 和 fixedqkl 从初始化起就禁用 Q 修正，保留同一片段顺序和选模规则。因为依据已查看的数据设计，两项属于探索性重训，不用来主张独立测试优势。

mode_proxy.csv 按传感器工况分段，对齐预测第 2 帧至结尾与对应的入站区间。统计同名分支的平均权重、最大权重分支与工况的一致比例、分段 RMSE。工况是传感器定义的代理标签。已把这个标签直接用作先验的 gated 不参加该诊断。
