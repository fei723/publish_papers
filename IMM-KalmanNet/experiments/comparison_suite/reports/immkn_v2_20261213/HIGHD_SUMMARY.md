# IMM-KN v2 × highD v1.0：真实高速公路轨迹探索（seed 17）

日期：2026-12-13。设备：Apple M5 CPU（网络FP32＋滤波代数FP64）。
性质：**探索性单种子开发验证**；测试集为已查看的固定holdout，非盲测；本轮无神经基线（KalmanNet/Joint-QR未在highD训练）。

## 数据协议（inputs/highd_v1/processed/protocol.json，先于任何评测落盘）

- highD v1.0：德国高速无人机轨迹，25Hz原生（dt=0.04），真实轨迹＋**人工观测噪声**（RML同类，非真实传感器融合）。
- 状态 (x,vx,y,vy)，仅位置观测 h；R=0.5²·I，逐轨迹因子 uniform(0.5,1.5)。
- 3模型 CV / CT(ω=±0.02)（ω依据：换道横向加速度~0.6 m/s² ÷ 车速~30 m/s）。
- Car、≥200帧；录像互斥划分 01–40训练池 / 41–50验证池 / 51–60测试池；seed 17 抽样 30/12/50。
- **数据完整性**：源zip仅 `11_tracks.csv` CRC-32损坏（245项中1项）；recording 11 在抽样前排除（训练池实际39段），已声明于 protocol.json `data_integrity`。
- 名义Q/转移：冻结 calibration() 训练残差校准；教师逐轨迹Q来自真值残差。
- 噪声种子 train 21000+i / val 31000+i / test 81000+100i；前2帧剔除。
- 轨迹特征：中位~313帧（12.5s），速度中位33 m/s，90%帧纵向加速度±0.5 m/s²内；
  test 50条中39条零换道、9条1次、2条2次；仅7–10%帧有明显横向运动。**切换稀疏且温和**。

## 门槛核验（全部通过）

- 解析 parity（vs 冻结legacy）：max|dx|=6.96e-13 / |du|=2.93e-14 / |dcov|=5.66e-15
- 学习 parity：distill 2.27e-13 / ft 2.31e-13；因果性、逐调用重置、隐状态不泄漏：OK
- 冻结哈希：FROZEN_SHA256.json 554项 0 违规；verify.py 35项通过
- 测试失败计数：distill 0 / ft 0 / 经典三对照各 0

## 训练

- 蒸馏（8网络×1200步序列TBPTT）val MSE：**Q 0.484**（cvct为0.039）、**P0–2 0.43–0.53**（弱）、S0–2 ≈0.043（良）、μ 0.039（良）。
  真实驾驶残差非高斯非平稳，Q/P 蒸馏显著难于合成任务。
- 微调（200步、Q/μ放开P/S冻结、选模含step 0）：**0中止**；val 3.768→**2.595@200**（改善31%；step 50/100曾恶化，150起反超）。

## 测试（50条；bootstrap CI95 seed 17×10000）

| 方法 | RMSE / m | CI95 / m |
|---|---:|---|
| **v2-ext100-ft-all-1000（Arm A，选模@1000）** | **0.70545** | [0.59892, 0.83412] |
| Oracle教师（逐轨迹真值Q，解析） | 1.01580 | [0.94525, 1.08810] |
| **Calibrated IMM（冻结对照）** | **1.04874** | [0.98149, 1.12364] |
| Mismatched IMM | 1.29576 | [1.09254, 1.51264] |
| v2-ft-all-1000（选模@300） | 1.53640 | [1.42655, 1.65364] |
| Adaptive IMM | 2.03187 | [1.86338, 2.22347] |
| v2-ft-all（P/S放开消融） | 2.72486 | [2.58529, 2.86467] |
| v2-ft | 3.56449 | [3.13701, 4.04336] |
| v2-distill | 4.54585 | [3.95353, 5.19986] |

95%覆盖率（NEES）：Calibrated 0.214 / Adaptive 0.182 / Mismatched 0.239——真实驾驶偏离CV/CT假设，协方差普遍过自信。
v2-ft 逐轨迹分位：中位2.97 / 90% 6.56 / 最大8.69 m——误差全面性而非个别发散。

## +FT(all) 消融（P/S 放开，2026-12-13 追加）

同一蒸馏起点、完全相同协议（200步、lr 3e-5、64帧、batch 16、选模含step 0），唯一变量＝P/S 放开。
学习 parity 3.09e-13 通过；**0 中止**；测试 0 失败。

- val：2.573@200（分层版 2.595@200，几乎打平）
- **test：2.725 [2.585, 2.865] vs 分层 3.564 [3.137, 4.043]——改善24%，CI不重叠**
- 逐轨迹配对：28/50 改善，平均差 −0.84 m
- 换道分层：零换道39条 3.309→2.706（−18%）；换道≥1的11条 **4.471→2.791（−38%）**——
  P/S 放开的收益集中在 CT 分支真正被使用的换道轨迹上
- 注意 val 几乎打平但 test 差异显著：val 为12条×600帧截断（种子31000），test 为50条全长（种子81000）；
  小验证集＋截断对 P/S 修复的分辨力不足

**判读**：
1. "冻结锁死误差"**部分成立**：放开 P/S 显著改善（尤其换道轨迹），证明分层冻结确实锁住了 CT 分支协方差近似误差。
2. **但追不上经典IMM/Oracle教师**（2.725 vs 1.049/1.016，仍2.6倍）：冻结不是唯一瓶颈，
   200步×3e-5 的预算不足以修复 P/S 蒸馏弱近似（val MSE 0.43–0.53），闭环复合误差仍在。
3. 稳定性：v2 持久隐状态＋噪声特征下全放开 0 中止（对照 v1 RML 全量学习曾非有限中止）。

## 长预算臂：+FT(all, 1000步)（预先声明，2026-12-13 追加）

同一蒸馏起点、全放开、lr 3e-5、其余协议不变，仅预算 200→1000 步（eval-every 50，选模含 step 0）。
学习 parity 4.02e-13 通过；0 中止；测试 0 失败。

- val 轨迹：2.573@200 → **1.408@300（谷底）** → 之后过拟合回升至 2.2–2.7；选模正确停在 @300
- **test：1.536 [1.427, 1.654]**，vs 200步臂 2.725——**50/50 逐轨迹全胜**，改善44%
- 换道分层：零换道 1.523 / 换道≥1 1.585——**换道劣势基本消失**（200步臂为 2.706/2.791，分层臂曾 3.309/4.471）
- 与经典IMM差距：1.536 vs 1.049（1.47倍，CI不重叠）——**大幅逼近但未追上**

**判读**：
1. **预算假设成立为主因**：200→300有效步即把 test 从 2.725 拉到 1.536；P/S 蒸馏弱近似可以在闭环微调中修复，
   只是 200 步远远不够。冻结＋短预算的组合才是 highd 缺口的主因。
2. **剩余0.49m缺口**与过拟合形态（300步后 val 回升）提示：30条训练轨迹×64帧段×固定噪声种子的监督信号有限，
   继续加步数同lr只会漂移；收窄需 lr 衰减/锚定正则/更多训练数据，而非更长同配置训练。
3. 论文叙事更新：highd 从"边界场景"变为"机制验证场景"——蒸馏近似误差可被闭环微调修复（预算充足时），
   修复后接近但仍逊于解析IMM；主张应落在校准/稳定性/机制，而非RMSE优越。

## Arm A：训练轨迹 30→100（2026-12-13，预声明后执行）

原 30/12/50 冻结产物不动；训练池追加70条（seed 18，与原30条及val/test互斥，已核验）→ train_ext 100条，
protocol_ext.json＋独立哈希先于训练落盘。名义Q/转移在100条上重新校准（方法用自己的训练数据，合法差异）。
全流程重训：distill 1200步 → ft_all 1000步（同协议）。学习parity 1.07e-13；0中止；测试0失败。

- 蒸馏：Q val 0.484→**0.353**（数据改善噪声辨识）；P 仍弱（0.47–0.53）；S 0.034–0.037
- 微调 val：2.537@0 → 1.95@850 → **0.520@1000**（900步后突破，仍在下降；30条版谷底1.408@300后过拟合）
- **test：0.705 [0.599, 0.834]——反超 Calibrated IMM 1.049（−33%）与 Oracle 教师 1.016（−31%），CI远低于两者**
- 换道分层：零换道 0.718 / 换道≥1 **0.660**——换道轨迹反而更好
- 逐轨迹分位：中位0.569 / 90% 1.339 / 最大2.445 m

**判读**：
1. **数据是主杠杆**：30条时300步即过拟合（监督信号不足）；100条解锁持续优化至1000步仍在改善。
   缺口归因链修正：冻结（部分）→ 预算（部分）→ **训练数据量（主导）**。
2. **反超Oracle的含义**：Oracle是"逐轨迹常数Q＋解析代数"的参考，不是绝对上界。真实驾驶的纵向加速度
   时间相关（非白噪声），常数Q解析滤波存在结构性失配（~1m）；持久GRU＋噪声特征的网络能在线辨识
   这种相关性并时变调制Q/S——这正是KalmanNet在RML上取胜的同一机制，在真实数据上复现。
3. **论文正面结果成立（探索性限定）**：真实高速轨迹上，蒸馏＋全放开闭环微调的IMM-KN显著优于
   校准解析IMM；主张仍需跨种子与NEES/覆盖率佐证，且本轮非盲测。

## NEES/覆盖率（冻结 score() 同口径，seed 17）

| 方法 | RMSE / m | 覆盖率95 | NEES均值 |
|---|---:|---:|---:|
| v2-ext100-ft-all | 0.705 | **0.864** | 15.6 |
| v2-30条-ft-all | 1.536 | 0.610 | 100.9 |
| Calibrated IMM | 1.049 | 0.214 | — |
| Adaptive IMM | 2.032 | 0.182 | — |

RMSE与校准双轴均优于经典；但0.864未达理想0.95、NEES均值15.6（理想2），尾部仍过自信。
评测入口 eval_candidate_cov.py（非冻结，镜像 run_final.score 的NEES语义）。

## 跨种子稳健性（29/41，同协议全流程；测试观测种子固定，配对比较）

| seed | val选模 | test RMSE / m | 覆盖率95 | 学习parity |
|---|---|---:|---:|---|
| 17 | 0.520@1000 | **0.705** | 0.864 | 通过 |
| 29 | 1.625@50 | 1.708 | 0.860 | du=8.5e-8超1e-8阈值（数值性） |
| 41 | 1.763@400 | 1.852 | 0.772 | 通过 |

**反超不稳健**：三种子均值≈1.42，仍逊于经典1.049。seed 17的900–1000步突破是窄优化盆地偶然命中；
29/41在1000步内卡平台。**覆盖率主张跨种子稳健**（0.77–0.86，均远高于经典0.214）。

seed 29 parity诊断：分歧自第278帧~1.9e-9起步、22步放大至6.4e-8（FP32/FP64边界差在病态条件下放大，
非语义分歧）；因果性/重置/不泄漏独立全过；阈值超限如实记录，未事后改门槛。

**假设已验证（见下节）**：好盆地所有种子可达、仅1000步不够 → 3000步臂三种子全部反超。

## 3000步长预算臂（预声明：同协议仅延长预算；三种子全流程）

**"好盆地所有种子可达"假设成立**——29/41分别在2700/2350步突破，1000步只是不够：

| seed | val选模 | test RMSE / m | CI95 | 覆盖率95 | NEES均值 | 配对胜经典 |
|---|---|---:|---|---:|---:|---:|
| 17 | 0.520@1000 | 0.70545 | [0.599, 0.834] | 0.864 | 15.6 | 43/50 |
| 29 | 0.454@2700 | **0.47519** | [0.460, 0.490] | **0.899** | **3.69** | **50/50** |
| 41 | 0.861@2350 | 0.89571 | [0.857, 0.934] | 0.772 | 13.0 | 42/50 |
| 经典IMM | — | 1.04874 | [0.981, 1.124] | 0.214 | — | — |

- **三种子均值0.692（比经典好34%），全部种子CI低于经典CI；反超跨种子稳健**
- 覆盖率0.772–0.899全部远高于经典0.214；seed 29 NEES均值3.69接近理想2（近乎完美校准）
- seed 29 parity在3000步bundle上通过（3.5e-13）——此前@50弱bundle的阈值超限是病态条件放大，好bundle数值性良好
- 三种子0中止、测试0失败；选模均只用val（17停在@1000、29@2700、41@2350，之后均过拟合回升）
- 配方升级：**100条训练＋全放开＋3000步＋val选模**；突破步数种子依赖（1000–2700），预算须覆盖最晚突破

## 神经基线对照（2026-12-13；公平预算预声明 protocol_neural.json，三种子）

协议（先于训练落盘 inputs/highd_v1/processed/protocol_neural.json）：
两基线各 **4200步端到端**（＝我们1200蒸馏＋3000微调总预算，§12.4对齐）；同 train_ext 100条；
同 val 12条选模（31000+i、前600帧、每100步、含step 0）；同 test 50条（81000+100i、skip 2）；
训练噪声增广镜像冻结结构但因子范围用 highD 协议 U(0.5,1.5)；CPU；种子17/29/41。
冻结模型只import（QRNet/rollout、adapters.official.KalmanNet＋vendor）；训练入口为非冻结镜像
（candidates/joint_qr/train_highd.py、candidates/kalmannet/train_highd.py＋adapter.py）。
KalmanNet 单模型网格（3模型×Q{.1,1,10}，val解析选）三种子均选 **CV＋Q×10**（解析val 0.863）；
translation centering 镜像 pilot。全部 0 中止、测试 0 失败；verify.py 35项通过。

| 方法 | seed17 | seed29 | seed41 | 均值 | 覆盖率95 | 选模步 |
|---|---:|---:|---:|---:|---:|---|
| **KalmanNet（4200步）** | **0.22189** | **0.22172** | **0.22022** | **0.221** | 无协方差输出 | 4100/3600/2900 |
| **Joint-QR（4200步）** | 0.31713 | 0.31537 | 0.31951 | 0.317 | 0.476–0.491 | 700/700/700 |
| v2 IMM-KN（1200+3000） | 0.70545 | 0.47519 | 0.89571 | 0.692 | **0.772–0.899** | 1000/2700/2350 |
| Calibrated IMM | — | — | — | 1.04874 | 0.214 | — |

CI95（rng17×10000）：KalmanNet [0.210,0.233] 量级、Joint-QR [0.301,0.334] 量级，三种子互叠；
两基线对经典 **50/50 逐轨迹全胜（每种子）**；换道分层无劣势（KalmanNet 零换道0.214/换道0.245）。
Joint-QR 700步后 val 过拟合回升（0.317→0.36），选模正确早停；KalmanNet 4200步仍在改善。
Joint-QR NEES均值≈16（覆盖率0.48）：RMSE强但协方差过自信，与经典同病。

**判读（重要负面结果，如实记录）**：
1. **highD 上 RMSE 主张对神经基线不成立**：KalmanNet 0.221 / Joint-QR 0.317 均显著优于 v2 0.692（2–3倍），
   跨种子稳健。此前"反超经典IMM"仍真，但"正面结果场景"的优越性主张必须收窄到** vs 解析IMM**。
2. **机制解释**：highD 近CV平滑驾驶（78%零换道）——单模型＋学习增益的 KalmanNet 接近该任务最优形态；
   IMM 3模型混合＋8网络大学习面在此是结构开销。蒸馏1200步模仿结构性失配教师（~1m）是预算负债：
   基线把全部4200步直接花在任务上。
3. **存活的主张＝校准轴**：v2 覆盖率0.77–0.90 高于 Joint-QR 0.48 与经典 0.21（KalmanNet无协方差不可比）；
   "学习版协方差校准优于解析与QR学习版"在 highD 成立。RMSE与校准不可兼得时需如实呈现权衡。
4. KalmanNet 在 highD 的大胜**佐证机制叙事本身**（持久记忆辨识相关噪声＞常数Q解析），
   但说明我们的蒸馏＋IMM载体不是该机制在此任务的最优实现。论文定位需相应修订（见结论5）。

## 结论（三种子17/29/41；探索性、非盲测）

1. **教师天花板不是瓶颈**：oracle教师1.016≈Calibrated IMM 1.049，教师本身够好；
   v2-ft 3.564 与教师的3.4倍缺口是**近似误差**（蒸馏Q/P弱＋P/S冻结锁死＋闭环复合）。
2. **P/S冻结机制第三个证据点＋消融定位**：cvct（P/S蒸馏良）微调破教师天花板；rml/mujoco/highd（P/S蒸馏弱）
   微调只能部分补救。highd +FT(all) 消融证明冻结确实锁住部分误差（放开后 −24%，换道轨迹 −38%），
   但同预算下仍追不上经典IMM——冻结是因素之一，短预算＋大学习面复合误差才是主缺口。
3. **真实数据新现象**：Adaptive IMM在真实轨迹上最差（Q膨胀对平滑驾驶过度反应），
   与合成CV/CT排序不同；覆盖率~0.2说明"校准协方差"动机在真实数据上成立且紧迫。
4. **任务结构**：highd切换稀疏温和（78%测试轨迹零换道）；30条训练时IMM＋大学习面是负资产，
   但100条＋充足预算后学习版全面反超——结构不是问题，监督信号才是。
5. 论文定位（神经基线后修订）：highD 上 v2 **仅对解析IMM成立RMSE优越**（0.692 vs 1.049，跨种子稳健）；
   **对神经基线不成立**（KalmanNet 0.221 / Joint-QR 0.317 均2–3倍优于v2）。
   存活主张：①校准轴全面领先（覆盖率0.77–0.90 vs Joint-QR 0.48 vs 经典0.21）；
   ②机制叙事（持久记忆辨识相关机动噪声＞常数Q解析）被 KalmanNet 的大胜独立佐证；
   ③蒸馏＋IMM 在近CV任务上是结构开销＋教师失配负债——方法学教训而非优越性证据。
   完整归因链：蒸馏近似误差→冻结锁误差（部分）→预算不足（部分）→数据量（主导）→3000步修复至反超解析，
   但终值仍逊于端到端单模型基线。
   限定：测试holdout已查看、非盲测；人工观测噪声（真实轨迹＋人工噪声，非真实传感器融合）。

## 未完成

- ~~highD神经基线对照~~ 已完成（见神经基线节；负面结果如实记录）
- 论文定位修订：highD 主张收窄为 vs 解析IMM＋校准轴；需与 cvct/rml/mujoco 的基线对照合并叙事
- 赢的配方（100条＋全放开＋3000步）与基线公平预算协议升格进 EXPERIMENT_PLAN 正式协议
- 覆盖率收尾（0.77–0.90→0.95，val上温度缩放/协方差校准）；cvct/rml/mujoco跨种子正式协议
- Arm B（lr余弦衰减＋教师锚定λ0.1）已实现未跑——3000步已解决漂移，留作消融

## 复现

```bash
# comparison_suite/ 下，../.venv/bin/python
python highd_data.py                                   # 导入（zip CRC损坏项自动排除并声明）
python -m candidates.immkn_persist_v1.parity_check     # 解析门槛（含highd）
python run_classical.py --dataset highd
python -m candidates.immkn_persist_v1.train distill --dataset highd --output runs/immkn_persist_v1/highd/seed_17
python -m candidates.immkn_persist_v1.parity_check runs/immkn_persist_v1/highd/seed_17/distill.pt highd
python -m candidates.immkn_persist_v1.train finetune --dataset highd \
  --bundle runs/immkn_persist_v1/highd/seed_17/distill.pt --output runs/immkn_persist_v1/highd/seed_17/ft
python run_candidate.py --dataset highd --factory candidates.immkn_persist_v1.adapter:build \
  --checkpoint runs/immkn_persist_v1/highd/seed_17/ft/finetuned.pt \
  --output runs/immkn_persist_v1/highd/seed_17/eval_ft --name IMMKN-persist-ft

# 神经基线（协议 inputs/highd_v1/processed/protocol_neural.json 先于训练落盘）
python -m candidates.joint_qr.train_highd --seed 17 --steps 4200 --output runs/neural_baselines/joint_qr/highd_seed17
python run_candidate.py --dataset highd --factory candidates.joint_qr.adapter:build \
  --checkpoint runs/neural_baselines/joint_qr/highd_seed17/weights.pt \
  --output runs/neural_baselines/joint_qr/highd_seed17/eval --name JointQR-highd-seed17
python eval_candidate_cov.py --checkpoint runs/neural_baselines/joint_qr/highd_seed17/weights.pt \
  --output runs/neural_baselines/joint_qr/highd_seed17/eval_cov --name JointQR-highd-seed17 \
  --factory candidates.joint_qr.adapter:build_cov
python -m candidates.kalmannet.train_highd --seed 17 --steps 4200 --output runs/neural_baselines/kalmannet/highd_seed17
python run_candidate.py --dataset highd --factory candidates.kalmannet.adapter:build \
  --checkpoint runs/neural_baselines/kalmannet/highd_seed17/weights.pt \
  --output runs/neural_baselines/kalmannet/highd_seed17/eval --name KalmanNet-highd-seed17
python summarize_neural_baselines.py                   # 三种子汇总（CI口径 rng17×10000）
```