# IMM-KN 蒸馏＋分层微调候选（EXPERIMENT_PLAN 第12节路线）

状态：**探索性单种子开发验证**，不是正式三种子协议结果，不替代任何冻结成绩。

原始内部参数学习路线（Π/Q/逐分支P/S）的可微 torch 重实现，支持"蒸馏预训练＋短程端到端微调"。
滤波语义与 `legacy/revision/consistent_imm.py` 逐帧一致（解析模式核验容差 1e-8，实测 ~1e-11）。

## 文件

- `model.py`：四个网络类（与 legacy/function.py 同名同构）、可微 IMM rollout、bundle 存取
- `parity_check.py`：numpy↔torch 一致性、因果性、逐轨迹重置核验（12.2 门槛）
- `train.py`：distill（解析教师监督）与 finetune（截断BPTT，Q/μ放开、P/S冻结）
- `adapter.py`：统一基准接口 `build(checkpoint, spec, device='cpu')`

## 命令（在 comparison_suite/ 下）

```bash
python -m candidates.immkn_distill_ft_v1.parity_check
python -m candidates.immkn_distill_ft_v1.train distill --dataset cvct --seed 17 \
  --output runs/immkn_distill_ft_v1/cvct/seed_17
python -m candidates.immkn_distill_ft_v1.parity_check runs/immkn_distill_ft_v1/cvct/seed_17/distill.pt
python -m candidates.immkn_distill_ft_v1.train finetune \
  --bundle runs/immkn_distill_ft_v1/cvct/seed_17/distill.pt \
  --output runs/immkn_distill_ft_v1/cvct/seed_17/ft
# 统一测试评测（50条，种子81000+100i，前两帧剔除）
python benchmark.py candidate --dataset cvct \
  --factory candidates.immkn_distill_ft_v1.adapter:build \
  --checkpoint runs/immkn_distill_ft_v1/cvct/seed_17/distill.pt \
  --name IMMKN-distill --output runs/immkn_distill_ft_v1/cvct/seed_17/eval_distill
```

## 协议要点

- 蒸馏教师：numpy 解析 IMM，逐轨迹 Q 来自训练集真值残差（仅训练期），观测种子 21000/31000；P 特征含 p0 上下文（与 legacy collect 语义一致）
- 微调：64帧截断 BPTT＋8帧 burn-in，位置 MSE/名义观测噪声迹，lr 3e-5，梯度裁剪1
- 分层：Q、μ 放开；P×n、S×n 冻结（保协方差语义，plan 12.3）
- 选模：验证集均值轨迹 RMSE，候选含"不微调"（step 0）；失败计数保留
- 推理：网络 FP32＋滤波代数 FP64，CPU；每条轨迹重置窗口缓冲