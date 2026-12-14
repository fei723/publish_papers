# CV/CT 神经公平对照：赢的配方 vs KalmanNet/Joint-QR（三种子，4200步对齐）

日期：2026-12-13。设备：Apple M5 CPU。性质：**探索性、非盲测**（holdout已查看）；
协议先于训练落盘：`reports/immkn_v2_20261213/protocol_cvct_neural.json`。
动机：highD 神经基线负面结果（近CV任务单模型最优）后，检验**切换真实存在时 IMM 路线能否公平胜出**。

## 协议

- 数据：冻结 cvct（inputs/previous），观测因子 U(100/150,200/150)；训练增广＝冻结原生
  log-uniform(.16,4)＋50%中点切换（基线与我们完全一致）。
- 预算：两基线各 **4200步端到端**；我们＝蒸馏1200＋**全放开微调3000**（highD赢的配方移植，
  cvct 首次跑全放开长预算；seed 17 复用已有蒸馏，29/41 新蒸馏）。
- 选模：val 8条（31000+i、前600帧）、每100步（我们每50步）、**含 step 0**；test 50条（81000+100i、skip 2）。
- KalmanNet 单模型网格（全部cvct模型×Q{.1,1,10}）仅val解析选；translation centering 镜像 pilot。
- 门槛：三种子学习 parity 1.4–2.3e-12（du≤1.9e-13）、因果/重置/不泄漏全过；
  训练 0 中止、测试 0 失败（全部方法）。经典三对照同入口重跑（Calibrated 10.15910 复现冻结值）。

## 测试（bootstrap CI95 rng17×10000；逐轨迹RMSE均值口径）

| 方法 | seed17 | seed29 | seed41 | 均值 | 胜经典 |
|---|---:|---:|---:|---:|---:|
| **v2 全放开3000（我们）** | **9.95664** | **9.95199** | **9.95942** | **9.956** | 43/41/44 /50 |
| Joint-QR（4200步） | 9.99578 | 10.05573 | 9.99879 | 10.017 | 41/37/41 /50 |
| KalmanNet（4200步） | 10.16492 | 10.14891 | 10.13689 | 10.150 | 20/22/24 /50 |
| Calibrated IMM | — | — | — | 10.15910 | — |

CI95：v2 [9.67,10.23] 量级（三种子几乎重合）；Joint-QR [9.72,10.31]；KalmanNet [9.84,10.45]。
选模步：v2 400/1200/1450（val 9.942/9.928/9.913，无过拟合崩塌）；
Joint-QR 3100/1700/3100；KalmanNet 3900/3100/2500。

**逐轨迹配对（v2 − 基线）**：
- vs KalmanNet：**47/48/46 /50 胜**，平均差 −0.208/−0.197/−0.178 m——稳健显著
- vs Joint-QR：**36/41/33 /50 胜**，平均差 −0.039/−0.104/−0.039 m——方向三种子一致、幅度小
  （符号检验单种子 p≈0.0013/<0.0001/0.016；合并110/150）

## 覆盖率/NEES（冻结 score() 同口径，eval_candidate_cov.py --dataset cvct）

| 方法 | 覆盖率95（17/29/41） | NEES均值（17/29/41） |
|---|---|---|
| **v2 全放开3000** | **0.945 / 0.949 / 0.957** | **2.03 / 1.98 / 1.86** |
| Joint-QR | 0.942 / 0.923 / 0.943 | 2.07 / 2.34 / 2.05 |
| Calibrated IMM | 0.950 | — |
| Adaptive IMM | 0.961 | — |
| Mismatched IMM | 0.804 | — |

cvct 合成噪声与模型假设匹配，**所有校准良好的方法都≈0.95**——v2 略优且跨种子最稳
（NEES 1.86–2.03 贴着理想2），但无戏剧性差异。**校准优势主张的差异化证据在 highD**
（真实驾驶失配：经典0.214 / Joint-QR 0.48 / v2 0.77–0.90）；合成集上"不破坏校准"才是主张
（微调全放开后 NEES 仍≈2，对照 Mismatched 0.804 说明失配才会崩坏）。

## 判读

1. **切换场景主张成立**：cvct 上 v2 全放开长预算 **三种子均值最优（9.956）**，
   胜 KalmanNet ~2%（配对46–48/50，稳健）、胜 Joint-QR ~0.6%（配对33–41/50，一致但小）。
   与 highD 合起来的图景自洽：**真实切换→IMM结构有收益；近CV平滑→单模型最优**。
2. **赢的配方移植成功**：全放开3000步 vs 旧分层200步（10.094）改善1.4%；
   跨种子方差极小（9.952–9.959，极差0.007）——蒸馏锚定＋长预算带来稳定性，
   对照 Joint-QR 极差0.060、KalmanNet 0.028。
3. **KalmanNet 在 cvct 优势消失**（10.150≈经典10.159，仅20–24/50胜）：
   单模型无法表达 CT 切换；highD 的 0.221 大胜是任务结构红利而非普适优越。
4. **Joint-QR 是最强对照**（10.017，小学习面＋IMM解析代数）：v2 对它的优势幅度小，
   论文主张应表述为"与最小学习面参照相当至小幅领先＋跨种子更稳"，不得夸大。
5. 限定：CI 有重叠（v2 vs Joint-QR），优越性靠配对方向一致性＋稳定性支撑；
   探索性非盲测；cvct 为合成切换（真实数据验证见 highD 的校准轴主张）。

## 复现

```bash
# comparison_suite/ 下，../.venv/bin/python；协议文件先于训练存在
python run_classical.py --dataset cvct
python -m candidates.joint_qr.train_highd --dataset cvct --seed 17 --steps 4200 --output runs/neural_baselines/joint_qr/cvct_seed17
python -m candidates.kalmannet.train_highd --dataset cvct --seed 17 --steps 4200 --output runs/neural_baselines/kalmannet/cvct_seed17
python -m candidates.immkn_persist_v1.train distill --dataset cvct --seed 29 --output runs/immkn_persist_v1/cvct/seed_29
python -m candidates.immkn_persist_v1.train finetune --dataset cvct --seed 29 \
  --bundle runs/immkn_persist_v1/cvct/seed_29/distill.pt --updates 3000 --tiers all --eval-every 50 \
  --output runs/immkn_persist_v1/cvct/seed_29/ft_all_3000
python -m candidates.immkn_persist_v1.parity_check runs/immkn_persist_v1/cvct/seed_29/ft_all_3000/finetuned.pt cvct
python run_candidate.py --dataset cvct --factory candidates.immkn_persist_v1.adapter:build \
  --checkpoint runs/immkn_persist_v1/cvct/seed_29/ft_all_3000/finetuned.pt \
  --output runs/immkn_persist_v1/cvct/seed_29/eval_ft_all_3000 --name IMMKN-v2-cvct-ftall3000-seed29
python summarize_cvct_neural.py
```