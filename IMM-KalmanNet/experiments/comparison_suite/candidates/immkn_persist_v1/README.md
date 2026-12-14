# IMM-KN v2：持久隐状态＋噪声特征（immkn_persist_v1）

## 当前流程索引（2026-12-14）

最新三种子流程使用逐头蒸馏1200＋全放开微调3000；完整实际设置、阶段命令、归档与已知待修协议见 [IMMKN_V2_WORKFLOW.md](../../docs/IMMKN_V2_WORKFLOW.md)。下文保留早期pilot的单种子/200步分层设置，不能把默认CLI值当成最新结果协议。


探索性候选（单种子开发验证，非正式协议）。相对 `immkn_distill_ft_v1` 的两处改动：

1. **持久隐状态**：GRU 隐状态贯穿整条轨迹（每次 rollout 调用重置），窗口=1；
   对照 KalmanNet/Joint-QR 的持久记忆，替代 v1 的 10 帧滑动窗。
2. **Joint-QR 式噪声特征（追加，legacy 特征保留为子集）**：
   - Q 输入 += 上一步融合归一化新息(m)、归一化观测差(m)、log噪声比(1)、模式概率u(n)
   - S_j 输入 += 分支归一化新息(m)、归一化观测差(m)、log噪声比(1)、先验概率(1)
   - P_j 输入与 mu MLP 不变；滤波代数与解析路径与 v1/冻结 legacy 完全一致。

蒸馏改为**序列截断 BPTT**（128帧段、burn-in 16、batch 8、1200步、Adam 1e-3、clip 10），
教师=v2 解析 rollout（已与冻结 numpy 参考 parity）。微调协议与 v1 相同
（200步、64帧、burn-in 8、batch 16、lr 3e-5、Q/μ放开 P/S冻结、验证选模含step 0）。

## 命令（comparison_suite/ 下，../.venv/bin/python）

```bash
# 门槛（解析三数据集；学习模式需bundle）
python -m candidates.immkn_persist_v1.parity_check
python -m candidates.immkn_persist_v1.parity_check runs/immkn_persist_v1/cvct/seed_17/distill.pt cvct

# 蒸馏＋微调
python -m candidates.immkn_persist_v1.train distill --dataset cvct --output runs/immkn_persist_v1/cvct/seed_17
python -m candidates.immkn_persist_v1.train finetune --dataset cvct \
  --bundle runs/immkn_persist_v1/cvct/seed_17/distill.pt --output runs/immkn_persist_v1/cvct/seed_17/ft

# 评测（统一入口，冻结测试协议）
python run_candidate.py --dataset cvct --factory candidates.immkn_persist_v1.adapter:build \
  --checkpoint runs/immkn_persist_v1/cvct/seed_17/ft/finetuned.pt \
  --output runs/immkn_persist_v1/cvct/seed_17/eval_ft --name IMMKN-persist-ft
```

冻结参考代码不可修改；学习模式语义 parity 用本目录 `numpy_reference.py` 镜像核验。
结果与失败记录见 `runs/immkn_persist_v1/`。