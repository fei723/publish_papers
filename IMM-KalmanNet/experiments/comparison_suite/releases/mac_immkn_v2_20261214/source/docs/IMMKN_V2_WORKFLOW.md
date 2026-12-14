# IMM-KN v2：当前蒸馏、训练与复现实验流程

整理日期：2026-12-14。此文档描述Mac当前实际实现，不改变已有训练算法或成绩。代码目录名`immkn_persist_v1`对应报告中的“IMM-KN v2”；它与5090的`structured_imm`是不同候选，不混用名称/检查点。v1滑动窗口候选`immkn_distill_ft_v1`保留作历史参考。

## 1. 总体数据流

```mermaid
flowchart LR
    A[固定轨迹划分与名义先验] --> B[解析IMM生成内部量教师]
    B --> C[逐头序列蒸馏]
    C --> D[distill.pt]
    D --> E[闭环状态误差微调]
    E --> F[验证集选择含step 0]
    F --> G[finetuned.pt]
    G --> H[实现一致性与因果检查]
    H --> I[统一评测与原始逐轨迹结果]
```

实际可训练内部量：共享Q、各分支P/S、混合代理mu；共`2*n_models+2`个网络。Q/P/S为GRU，mu为MLP。滤波保留交互混合、增益求解与Joseph协方差更新；P/S是学习式等效矩代理，不应无条件解释为已校准物理噪声。

## 2. 数据与教师

当前已跑数据为CV/CT、highD、RML-7、Slash MuJoCo；此前MAGNI/NCLT和Split/Ens的5090实验另存，未纳入这版v2对照。

- `common.load`读取冻结CV/CT/RML/MuJoCo划分与标定；`highd_data.load_highd`读取highD，`--extended`训练使用100条轨迹。
- 教师观测种子：训练21000+i、验证31000+i；教师的逐轨迹Q由该轨迹真值残差离线估计，观测方差因子按原数据规则。真值只用于离线监督/评测，不作推理输入。
- `teacher_records`运行解析v2 rollout，记录Q/P/S/mu特征和目标。特征均值/标准差及目标RMS尺度仅从训练集拟合。

## 3. 阶段一：逐头蒸馏

`candidates/immkn_persist_v1/train.py distill`：每个头单独Adam训练1200更新，lr=1e-3、batch8、片段128帧、burn-in16、梯度裁剪10，按各头验证MSE选择权重，保存`distill.pt`及`distill_log.json`。

GRU在片段内保持隐藏状态，每个抽样片段重新初始化；这是片段内BPTT，不是跨原轨迹连续块携带状态的全序列TBPTT。推理时单次rollout内的隐藏状态持续到序列末，并在新轨迹开始重置。

## 4. 阶段二：闭环微调

近期结果使用`--tiers all --updates 3000`，不同于CLI默认的200更新、Q/mu开放而P/S冻结的`tiered`历史设置。

- 最新常用参数：Adam lr=3e-5、batch16、64帧、burn-in8、clip1。
- 默认不加锚定项（anchor=0）、不衰减LR；其他试验臂要单列，不能与默认结果混合。
- 当前实现先生成每条训练轨迹的固定带噪观测，再随机截片；微调没有每步重新采噪或中点方差切换。
- 目标是位置状态误差除以名义位置观测噪声迹；每50更新按验证位置RMSE选整个bundle，包含step0不微调候选。
- 验证观测31000+i、前600帧；推理网络FP32，滤波代数FP64。当前入口限定CPU，不能直接通过改cuda命令当作GPU适配。

## 5. 统一命令

在`IMM-KalmanNet/experiments/comparison_suite`目录运行。Python建议用`../.venv/bin/python`；5090可设置`PYTHON_BIN`为仓库根目录venv。

```bash
# 每个命令单独执行一个阶段；不会自动跑测试或改论文
bash scripts/run_immkn_v2.sh distill cvct 17 /tmp/immkn_v2_new
bash scripts/run_immkn_v2.sh finetune cvct 17 /tmp/immkn_v2_new
bash scripts/run_immkn_v2.sh parity cvct 17 /tmp/immkn_v2_new

# highD helper在两个训练阶段均传入--extended
bash scripts/run_immkn_v2.sh distill highd 17 /tmp/immkn_v2_new
bash scripts/run_immkn_v2.sh finetune highd 17 /tmp/immkn_v2_new

# 只检查将执行的命令，不启动训练
DRY_RUN=1 bash scripts/run_immkn_v2.sh finetune rml 29 /tmp/immkn_v2_new
```

helper默认蒸馏1200/微调3000/tiers all，支持`DISTILL_STEPS`、`FT_UPDATES`、`THREADS`和`PYTHON_BIN`显式覆盖。`IMMKN_INIT_BUNDLE`可指向归档的distill.pt；已有输出目录拒绝覆盖。评测仍使用`run_candidate.py`、`eval_candidate_cov.py`，不自动触发。

## 6. 当前必须保留的协议限定

1. 蒸馏1200是每头预算，不是总共1200；CVCT/highD/RML/MuJoCo分别有6/8/12/10个头。不能将其与3000微调直接合并称“4200等计算预算”。
2. 两个神经对照每步重新加噪并有50%中点变化，v2当前微调使用固定带噪片段；已有报告的“相同增广”需后续统一或更正，不据此独立归因结构贡献。
3. highD训练`extended=True`使用100条标定，现有评测/经典入口默认30条标定；Q/Pi确实不同。先验随检查点固定和评测范围的修正是后续任务。当前流程归档保留原行为，不伪称已修好。
4. v2每50步选模，对照每100步；验证前600帧与5090完整验证协议不同。实现parity只能证明两实现一致，不能证明先验/预算/数据协议公平。
5. highD覆盖率有改善但未达0.95；应补NLL/椭圆面积，不仅靠覆盖率称校准充分。MuJoCo协方差扩展入口目前只用trial0，位置主表则平均3次重复。
6. 已多次查看的测试集为探索性、非盲测；三训练种子同一50条轨迹不能算150个独立测试样本。失败不从总体统计中静默移除。

## 7. 归档与后续修改

本次不可变归档：`releases/mac_immkn_v2_20261214/`，包含最新候选的distill/finetuned权重、训练记录、位置和可用协方差评测、神经对照选中权重/记录、经典逐轨迹评测、数据先验/源码身份和SHA256。

`SOURCE_INDEX.json`保存原runs路径到归档文件的映射。`scripts/restore_immkn_v2_release.py`可将归档恢复到被忽略的runs路径以继续使用原命令；已有内容只有哈希一致才跳过，否则拒绝覆盖。恢复不启动训练。

后续调整请新建输出目录/版本，先记录统一协议，再训练和评测。原始大数据、教师缓存、虚拟环境、Git历史和中文论文草稿不进入本次实验归档。
