# RML/MuJoCo 神经公平对照：赢的配方移植到边界数据集（三种子，4200步对齐）

日期：2026-12-13。设备：Apple M5 CPU。性质：**探索性、非盲测**（holdout已查看）；
协议先于训练落盘：`reports/immkn_v2_20261213/protocol_rml_mujoco_neural.json`。
动机：补齐四数据集公平总表；检验 highD/cvct 赢的配方（蒸馏1200＋全放开3000）能否收窄边界缺口。
**预声明预期：边界数据集对神经基线大概率仍为负面——目标是诚实完整的表，不是翻盘。**

## 协议

- 数据：冻结 inputs/previous；观测因子 rml U(0,2)、mujoco 1；训练增广＝冻结原生
  log-uniform(.16,4)＋50%中点切换（基线与我们完全一致）。
- 预算：两基线各 **4200步端到端**；我们＝蒸馏1200＋全放开微调3000（seed 17 复用已有蒸馏，29/41 新蒸馏）。
- 选模：val（31000+i、前600帧）、每100步（我们每50步）、含 step 0；
  test rml 50条 / mujoco 30条×3噪声重复（81000+100i+trial），**重复先逐轨迹平均**再统计（冻结聚合口径）。
- KalmanNet 单模型网格（全部模型×Q{.1,1,10}）仅val解析选；translation centering 镜像 pilot。
- 门槛：三种子学习 parity 全过（rml ~1e-14、mujoco ~1e-14量级）、因果/重置/不泄漏全过；
  **训练 0 中止、测试 0 失败（全部方法）**——v1 时代 rml 全量学习非有限中止的问题在 v2＋长预算下彻底消失。

## RML-7 测试（bootstrap CI95 rng17×10000；逐轨迹RMSE均值口径）

| 方法 | seed17 | seed29 | seed41 | 均值 | 胜经典 |
|---|---:|---:|---:|---:|---:|
| KalmanNet（4200步） | 0.11303 | 0.11327 | 0.11260 | **0.11296** | 50/49/50 /50 |
| Joint-QR（4200步） | 0.11595 | 0.11671 | 0.11596 | 0.11621 | 50/50/50 /50 |
| **v2 全放开3000（我们）** | 0.13059 | 0.12459 | 0.12931 | 0.12816 | 50/50/50 /50 |
| Calibrated IMM | — | — | — | 0.16163 | — |

选模步：v2 900/2350/1250（val 0.1320/0.1300/0.1315，蒸馏基线 0.1799/0.1781/0.1745）；
KalmanNet 4000/3200/4200；Joint-QR 4200/4000/3800。

**逐轨迹配对（v2 − 基线，正=我们差）**：
- vs KalmanNet：仅 **5/8/4 /50 胜**，平均差 +0.0176/+0.0113/+0.0167 m——稳健负面
- vs Joint-QR：仅 **8/10/3 /50 胜**，平均差 +0.0146/+0.0079/+0.0134 m——稳健负面

**配方移植收益**：旧分层200步 0.17226 → 0.12816（**−25.6%**）；对 KalmanNet 缺口从
旧配方 vs pilot 的 ~42% 收窄到公平口径的 **13.5%**，但未反超。胜经典幅度 21%（50/50 全胜每种子）。

## MuJoCo 测试（30条×3重复先平均；同CI口径）

| 方法 | seed17 | seed29 | seed41 | 均值 | 胜经典 |
|---|---:|---:|---:|---:|---:|
| Joint-QR（4200步） | 0.02037 | 0.02029 | 0.02039 | **0.02035** | 26/26/26 /30 |
| Calibrated IMM | — | — | — | 0.02107 | — |
| KalmanNet（4200步） | 0.02196 | 0.02189 | 0.02180 | 0.02189 | 1/0/2 /30 |
| **v2 全放开3000（我们）** | 0.02213 | 0.02229 | 0.02205 | 0.02216 | 0/0/2 /30 |

选模步：v2 3000/2850/1850（val 0.02162/0.02202/0.02266，蒸馏基线 0.02720/0.02603/0.02625；
seed17 到预算末仍在改善，29/41 后段过拟合回升、选模正确早停）；
KalmanNet 3800/3600/4100；Joint-QR 3800/4200/4000。

**逐轨迹配对（v2 − 基线）**：
- vs KalmanNet：**19/7/5 /30 胜**，平均差 +0.00017/+0.00039/+0.00024 m——均值口径小幅落后，
  seed17 胜场多但尾部大误差拉高均值（方向不一致，如实记录）
- vs Joint-QR：**0/0/2 /30 胜**，平均差 +0.0018/+0.0020/+0.0017 m——稳健负面

**配方移植收益**：旧分层200步 0.02915 → 0.02216（**−24.0%**）；但**仍逊经典 5.2%**，
四方法中垫底。KalmanNet 也逊经典 3.9%；Joint-QR 是唯一稳定胜经典的神经方法（−3.4%）。

## 四数据集公平总表（三种子均值；同4200步预算、同冻结数据/增广/选模/测试口径）

| 数据集 | v2（我们） | Joint-QR | KalmanNet | Calibrated IMM | v2 名次 |
|---|---:|---:|---:|---:|---|
| cvct（真实切换） | **9.956** | 10.017 | 10.150 | 10.159 | **1/4** |
| highD（近CV真实驾驶） | 0.692 | 0.317 | **0.221** | 1.049 | 3/4（胜经典） |
| rml（五假设近同） | 0.12816 | 0.11621 | **0.11296** | 0.16163 | 3/4（胜经典） |
| mujoco（平滑单 regime） | 0.02216 | **0.02035** | 0.02189 | 0.02107 | 4/4（逊经典） |

## 判读

1. **边界数据集负面结果在公平预算＋赢的配方下依然成立**（与预声明预期一致）：
   rml 稳健逊两基线 13–15%（配对仅3–10/50胜）；mujoco 逊 Joint-QR ~9%、甚至逊经典 5%。
   配方移植带来大幅改善（−26%/−24%）但**不翻盘**——缺口主因是结构而非预算。
2. **结构解释与 cvct/highD 完全自洽**：rml 五假设近同、无真实切换，mujoco 平滑单 regime——
   IMM 混合＋8网络大学习面是纯开销；单模型 KalmanNet（rml）或小学习面 Joint-QR（mujoco）最优。
   **真实切换→IMM路线赢（cvct）；平滑/单regime→单模型或最小学习面赢（highD/rml/mujoco）**。
3. **mujoco 上经典 IMM 已是强基线**（0.02107，覆盖率0.959）：两个单模型神经方法都没赢它，
   只有小学习面＋IMM解析代数的 Joint-QR 稳定小胜。v2 的大学习面误差闭环复合在此代价最大。
4. **稳定性主张跨四数据集成立**：全部 0 中止 0 失败、parity/因果门槛全过；
   v2 跨种子极差 rml 0.006、mujoco 0.00024，选模含 step 0 与早停机制正常工作。
5. 论文定位：**RMSE 优越性主张只在 cvct（真实切换）成立**；highD/rml 表述为"胜经典 IMM、
   逊神经基线"；mujoco 如实报告为边界失败案例。校准轴主张的差异化证据在 highD
   （rml/mujoco 经典覆盖率已 0.953/0.959 近理想，合成匹配噪声下无差异化空间，本轮未测候选覆盖率）。
6. 限定：探索性非盲测；CI 口径与冻结聚合一致；mujoco v2 vs KalmanNet 配对方向跨种子不一致，
   均值差异小（~1%），该对比表述为"相当至小幅落后"。

## 复现

```bash
# comparison_suite/ 下，../.venv/bin/python；协议文件先于训练存在
python run_classical.py --dataset rml && python run_classical.py --dataset mujoco
python -m candidates.joint_qr.train_highd --dataset rml --seed 17 --steps 4200 --output runs/neural_baselines/joint_qr/rml_seed17
python -m candidates.kalmannet.train_highd --dataset rml --seed 17 --steps 4200 --output runs/neural_baselines/kalmannet/rml_seed17
python -m candidates.immkn_persist_v1.train distill --dataset rml --seed 29 --output runs/immkn_persist_v1/rml/seed_29
python -m candidates.immkn_persist_v1.train finetune --dataset rml --seed 29 \
  --bundle runs/immkn_persist_v1/rml/seed_29/distill.pt --updates 3000 --tiers all --eval-every 50 \
  --output runs/immkn_persist_v1/rml/seed_29/ft_all_3000
python -m candidates.immkn_persist_v1.parity_check runs/immkn_persist_v1/rml/seed_29/ft_all_3000/finetuned.pt rml
python run_candidate.py --dataset rml --factory candidates.immkn_persist_v1.adapter:build \
  --checkpoint runs/immkn_persist_v1/rml/seed_29/ft_all_3000/finetuned.pt \
  --output runs/immkn_persist_v1/rml/seed_29/eval_ft_all_3000 --name IMMKN-v2-rml-ftall3000-seed29
python summarize_cvct_neural.py --dataset rml   # mujoco 同理
```