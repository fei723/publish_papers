# IMM-KN v3 平面差分试验

本目录保留原六头版的差分思路。解析 IMM 负责交互、预测、增益和 Joseph 协方差更新。神经网络只修正过程噪声尺度、二维观测噪声尺度和转移概率。模型结构相同，权重按任务分别训练。

## 输入与时序

CV/CT 的状态按索引 0、2、1、3 重排为平面位置和速度。NCLT 由七维状态投影为 [x,y,v cos θ,v sin θ]。轮速、陀螺仪及航向只用于解析更新。GRU 每个观测时隙执行一次，输入按分量用 asinh 压缩。

|特征|维度|实现|
|---|---:|---|
|F1|2|当前与上一次有效观测之差除以相隔时隙数|
|F2|2M|各模型的二维位置新息|
|F4|4|上一次观测时隙的后验平面状态减去对同一融合状态分别应用各运动模型后按概率加权的预测|
|模式概率|M|位置观测校正前的模式概率|
|观测可用性与时序特征|2|有效标志与 log1p 变换后的有效观测间隔|

M 为模型数。CV/CT 有 2 个模型、14 维输入，NCLT 有 4 个模型、20 维输入。GRU 隐状态均为 24 维。缺测时 F1、F2 为零，继续预测并累计间隔，跳过位置观测校正和协方差匹配。NCLT 每秒包含 5 个物理步，F4 基于该秒末的最后一个 200 ms 预测步。F4 先融合再投影预测。此实现没有直接向网络提供轮速、角速度、绝对坐标或真值。

前一时隙的隐藏状态修正下一时隙的 Q 和 Π。Q 乘 exp(tanh(a))，Π 逐行执行 softmax(log Π + tanh(b))。当前时隙观测到达后更新隐藏状态，R 取 D R_adapt D，D 的对角元为 exp(0.5 tanh(c))。位置校正后更新解析创新协方差匹配基准。所有输出层零初始化。两项任务都以 Adaptive IMM 为初始解，NCLT 采用 P0 扩展选择的 0.1Q 和 100R，初始位置协方差不缩放。

## 精简版与历史权重

默认输入保留 F1、F2、F4、模式概率、观测标志与间隔，共 8 + 3M 维。递推缓存移除历史分支平面状态，共 8 项。旧缓存不能跨版本续接。CV/CT 保持原时间对齐，从第三帧开始输出。历史全宽权重可用 V3.from_weights(path, spec) 或 V3.from_weights(path, R=R) 读取。P1 消融仍需恢复相应屏蔽。

以下命令仅对 A3 屏蔽训练的权重删除对应输入列，并复核两个验证集。转换得到的是最佳非零诊断检查点，NCLT 含解析初值的正式选模仍选第 0 步。旧版完整模型的 F3 权重有实际贡献，不能按 A3 等价转换。

```bash
out="$HOME/ws_tianji_sharpa/output"
python -m candidates.immkn_v3.compact_a3 "$out/nclt27_gpu" "$out/immkn_v3_p1_seed17" "$out/immkn_v3_noF3"
python -m candidates.immkn_v3.export_view "$out/nclt27_gpu" "$out/immkn_v3_noF3" "$out/immkn_v3_noF3/index.html"
```

## 快速验证

从 comparison_suite 执行。第三个参数是新的输出根目录，已有的同名任务子目录不会被覆盖。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$HOME/ws_tianji_sharpa/output
python -m candidates.immkn_v3.test "$out/nclt27_gpu"
python -u -m candidates.immkn_v3.pilot cvct "$out/nclt27_gpu" "$out/immkn_v3_pilot"
python -u -m candidates.immkn_v3.pilot nclt "$out/nclt27_gpu" "$out/immkn_v3_pilot"
python -m candidates.immkn_v3.report "$out/immkn_v3_pilot"
```

种子 17、29、41，Adam 学习率 0.001，裁剪梯度范数 1，归一化二维位置 MSE 加 0.01 倍残差正则。零输出已精确复现解析先验，本轮直接微调，没有额外教师蒸馏。CV/CT 使用 CPU，20/8/50 条轨迹，12 条 64 帧片段一批，前 8 帧不计损失。验证每条前 600 帧，候选步 0、100、200。NCLT 在 CUDA 训练，22/2/3 个日期，逐训练日各抽一个 320 秒片段，16 秒截断梯度并传递滤波状态和 GRU 记忆，每段前 3 秒不计损失。候选步 0、60、120。整日验证。两项任务均按验证记录等权平均位置 RMSE 选模，保留第 0 步回退。测试为逐轨迹或逐日期连续递推，跳过起始两帧。历史开发已使用这些测试记录，试验用于筛选架构，不作为独立盲测。

### 补充诊断

CV/CT 短片段出现验证回退后，另按同样 200 步、每步 62 次预测和 56 帧损失，连续传递 10 段的状态与记忆。首段 64 帧，此后各段与前段共享一个边界观测，梯度在边界截断。此组与短片段的抽样窗口不同。冻结第 100 步短窗口权重后另做关闭分支的验证集敏感性分析，no_q 仅为推理时屏蔽 Q 修正的补充测试，没有重新训练。所有附加分析均属探索性。

```bash
d=$out/immkn_v3_pilot
python -m candidates.immkn_v3.pilot cvct "$out/nclt27_gpu" "$d/continuous" --continuous
python -m candidates.immkn_v3.diagnose "$d/cvct"
python -m candidates.immkn_v3.no_q "$d/cvct"
python -m candidates.immkn_v3.after_fit "$out/nclt27_gpu" "$d"
python -m candidates.immkn_v3.report "$d"
```

## 长程监督与窗口长度对照

新版训练器 long_train.py 不改变推理输入。长窗口指连续传递滤波状态和 GRU 状态的总时长。GRU 在线逐次更新，没有等待完整窗口的延迟。CV/CT 每次回传覆盖 62 个预测步，短组和长组分别连续递推 620 和 2480 步。NCLT 每次回传覆盖 16 秒，短组和长组分别递推 320 和 1600 秒。NCLT 仅从 GPS 有效的时刻开始，每批每天一个片段，排除整段内轮速或 IMU 超时的窗口。训练循环不会人为延长记录或跨越日期。

每个片段开头只预热一次，CV/CT 跳过最初 6 个预测步，NCLT 跳过最初 3 秒。每次更新计算各记录自己的平面位置 RMSE，加 0.35 倍的跨段偏差范数。这一项先对当前段和至多前三段各自的二维位置误差均值做等权平均，再取欧氏范数。两项除以原始观测协方差迹的平方根，并加 0.01 倍的残差正则。历史段已截断梯度，监督窗口最长为 248 帧或 64 秒。参考位置只出现在训练损失和离线评估中。CLIP 梯度范数为 1，三个种子的参数、采样器、优化器及检查点相互独立，NCLT 合并批量运行 GPU 核函数。

保留解析初始化，Adam 学习率 0.001。上限 1000 步，每 100 步全验证，至少训练 300 步，连续 300 步无超过 0.1% 的累计相对改善则停。选模使用最小验证误差，允许第 0 步。另存非零检查点结果用于回退分析。CV/CT 验证沿用前 600 帧，NCLT 验证为两个完整日期。两组对照使用同一新损失，和先前 pilot 的差异还包括损失、起点、预热和预算，不能单独归因于损失项。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$HOME/ws_tianji_sharpa/output
d=$out/immkn_v3_long
python -m candidates.immkn_v3.test_long
for mode in long short; do
  dest=$d
  opts=()
  if [[ $mode == short ]]; then dest=$d/short; opts=(--short); fi
  mkdir -p "$dest"
  python -u -m candidates.immkn_v3.long_train nclt "$out/nclt27_gpu" "$dest" "${opts[@]}" > "$dest/nclt.log" 2>&1 &
  for seed in 17 29 41; do
    python -u -m candidates.immkn_v3.long_train cvct "$out/nclt27_gpu" "$dest" "$seed" "${opts[@]}" > "$dest/cvct_$seed.log" 2>&1 &
  done
  wait
done
python -m candidates.immkn_v3.coverage "$out/nclt27_gpu" "$d"
python -m candidates.immkn_v3.long_report "$d"
```

coverage.json 是按种子模拟固定 300 和 1000 步的覆盖情况，实际提前停止时不一定达到相应预算。长组用于连续运行压力测试，不要求在其他任务上采用相同的绝对时长。

## 统一 256 / 32 方案

`--uniform` 用连续 256 个预测步和 32 步 TBPTT 替换旧的任务特定长度。初始化帧额外读入，CV/CT 两帧，NCLT 一帧。每次连续采样包含八次参数更新。对于 NCLT，32 个观测时隙对应 160 个物理递推步，缺测时隙仍计入时长。损失与 long_train 相同，四段偏差项的时域相应变化。验证集、选模规则和测试口径保持不变。默认设置和 --short 仍可用。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$HOME/ws_tianji_sharpa/output
d=$out/immkn_v3_uniform256
python -m candidates.immkn_v3.test_uniform
python -m candidates.immkn_v3.test_long
mkdir "$d"
python -u -m candidates.immkn_v3.long_train nclt "$out/nclt27_gpu" "$d" --uniform > "$d/nclt.log" 2>&1 &
for seed in 17 29 41; do
  python -u -m candidates.immkn_v3.long_train cvct "$out/nclt27_gpu" "$d" "$seed" --uniform > "$d/cvct_$seed.log" 2>&1 &
done
wait
python -m candidates.immkn_v3.validation_audit "$out/nclt27_gpu" "$d"
python -m candidates.immkn_v3.uniform_report "$d" "$out/immkn_v3_long"
```

诊断脚本在两个验证日对固定第 100 步模型逐支屏蔽 Q、R 或 Pi 的输出修正，不重训、不改变早停和选模。gps_present 与 gps_missing 分别按该秒是否有有效位置观测分组，均从第二秒开始计分。R 倍率指网络作用于自适应测量协方差对角元的额外倍率，未包含后续鲁棒门控。此分析仅衡量已训练权重对不同分支的敏感性。

对第 100 步异常区间的后续复核可在主训练和首次诊断完成后执行。audit_plot 用验证参考轨迹计算事后误差，在每个验证日固定一个 60 秒区间。随后只复核同一区间，避免重新挑选片段。数值单位为米，图中学习方法的曲线为三种子逐时刻误差均值。

```bash
python -m candidates.immkn_v3.audit_plot "$out/nclt27_gpu" "$d"
for step in 200 300; do
  python -m candidates.immkn_v3.validation_audit "$out/nclt27_gpu" "$d" "$step"
done
python -m candidates.immkn_v3.confirm "$d"
```

### 固定权重的 R 残差诊断

在 comparison_suite 下执行，out 指向已有数据和训练结果的根目录，dest 须为新目录。沿用 256/32 的非零验证检查点，仅干预 R 分支输出。各分支单独递推，后续状态和网络输出允许随之变化。NCLT 正式选模仍包含第 0 步，这里的敏感性分析不替代正式结果。

```bash
dest="$out/immkn_v3_r_guard"
python -m candidates.immkn_v3.test_r_study
python -m candidates.immkn_v3.r_study "$out/nclt27_gpu" "$out/immkn_v3_uniform256" "$dest"
python -m candidates.immkn_v3.r_report "$out/immkn_v3_uniform256" "$dest"
```

### 交互式模型结构与验证集回放

在 comparison_suite 目录下，使用原训练环境执行以下命令。

```bash
out="$HOME/ws_tianji_sharpa/output"
python -m candidates.immkn_v3.export_view "$out/nclt27_gpu" "$out/immkn_v3_uniform256" "$out/immkn_v3_view/index.html"
```

用浏览器打开导出的 index.html。view.html 是带数据占位符的源模板。导出脚本读取 seed 17 的 trained 非零检查点，在推理时记录 GRU 输入、隐藏状态、两个输出头和滤波结果。NCLT 从记录起点递推后截取 2044 至 2304 秒，CV/CT 使用第一条验证轨迹的前 600 帧。仅用于结构诊断。导出页面内嵌验证集数值，无需网络。

### P1 输入消融初筛

从 comparison_suite 运行。保持原始 256/32 训练协议、种子 17、相同初始化及数据顺序，单次训练 300 步。每 100 步保存并验证，0 步共用解析初值。只使用验证集选模。按 A0 至 A7、B0、B1 的顺序记录 NCLT 批量训练的损失。A7 按位置更新前的模式概率加权平均各分支原始 F3，保留 4 维并补零。B0 为新息加有效掩码，B1 再加入 F1。所有版本使用相同参数预算，通道屏蔽不缩减参数量。历史 P1 使用 legacy_f3=True。加载权重时必须先调用 input_p1.masked(net, tag) 重新安装相应的输入处理。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$HOME/ws_tianji_sharpa/output"
d="$out/immkn_v3_p1_seed17"
mkdir -p "$d"
for bank in nclt cvct; do
  (python -u -m candidates.immkn_v3.input_p1 "$bank" "$out/nclt27_gpu" "$d" >"$d/$bank.log" 2>&1; echo $? >"$d/$bank.exit") &
done
wait
python -m candidates.immkn_v3.test_input_p1 "$d" "$out/nclt27_gpu"
python -m candidates.immkn_v3.input_report "$d"
```

重复运行须换新输出目录。检查两个退出码和 done 文件。原训练中的 CV/CT 数据加载器会一并构造测试数组，P1 不对其做推理或评分。
