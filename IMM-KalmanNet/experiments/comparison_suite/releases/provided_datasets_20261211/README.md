# FilterNet 提供的数据：独立接入与传统滤波评测

本任务只搬入源仓库实际提供的数据，以及生成/预处理源码快照，不整合 FilterNet 的神经网络方法，不依赖其缺失的 hybrid_model/dataset 类。原有 CV/CT、RML-7、MuJoCo 及自建 RK4 Lorenz 任务保持不变，论文未修改。

## 文件与来源

固定输入：`inputs/filternet_datasets_v1/`。

- `raw/`：原仓库文件原样保留，共18个数据文件；不是重新下载的原始高频NCLT传感器CSV。
- `processed/`：独立NPZ，转换后评测不再依赖 pickle 或 FilterNet 安装。
- `source_snapshot/`：原生成器、参数与NCLT预处理脚本，仅供追溯；不作为新评测入口执行。
- `INDEX.json`：源仓库URL、提交、14组设置及目录；`SHA256.json`：全部输入校验值。

来源 https://github.com/SongJgit/filternet ，提交43473e0f50e8e9bc4713984d5871a40832a8a247。

| 数据 | 设置 | 原划分 | 当前处理 |
|---|---|---|---|
| Lorenz | q=0.0001，r=0.1/1/10/100/1000 | 每档800/100/100条，每条100步 | 修正时间索引后99步 |
| NL-UCM | q=0.001，r=0.001/0.01/0.1/1/10/100/1000 | 每档400/50/50条，每条100步 | 修正时间索引后99步 |
| NCLT | 普通GPS、RTK输入两个版本 | 每版本22/2/3个采集日期 | 保留1Hz序列、原缺测及原参考轨迹 |

同一NCLT日期的GPS/RTK结果是配对条件，不是两条独立机器人试验。合成数据不同噪声文件保留各自的轨迹/划分，不宣称其真值轨迹一致，也不把噪声扫描解释为严格配对实验。

## 一帧对齐

源合成生成器先生成 `X[0..T]`，观测 `Y[k]=h(X[k])+v[k]`，却保存 `X[1..T]`。本转换按源码的物理时间固定取：

```text
truth = stored_X[:, :-1]
observations = stored_Y[:, 1:]
```

得到物理时刻1..T-1的同步配对；不是在测试集上搜索最佳延迟。原文件不改动，处理后每条轨迹保留99步。低噪声文件的残差方差核验支持该处理。NL-UCM的观测是极坐标距离/方位角，不能把其两个观测直接当成x/y。

## 动力学与对照

- Lorenz：实现源生成器使用的状态相关矩阵指数5阶Taylor映射及完整离散雅可比，避免把本任务误当成此前RK4 Lorenz；rho假设26/28/30。
- NL-UCM：每步旋转10°；观测为距离/方位角。IMM使用8°/10°/12°参数假设。角度创新按圆周差处理；高角噪声时属于局部高斯近似，不能据其表现给出最优性保证。
- NCLT：六维 `[North,East,vN,vE,heading,omega]`，以左右轮速和源文件IMU航向/角速度作控制输入，GPS为二维位置更新。过程采用源预处理约定的1s区间；控制输入row k用于row k-1到row k。未执行原始高频IMU加速度积分，也未复现VINS。
- NCLT的轮速尺度假设为0.9/1.0/1.1；这些是参数不确定性假设，不是“直行/转弯/静止”的真实模式标签。
- 所有Calibrated组的Q/R仅由训练集过程/观测残差二阶矩估计，未使用验证或测试集调参。Adaptive组按创新在线更新对角R；Mismatched组固定种子扰动Q/R与转移矩阵。使用Joseph协方差更新和数值正定修正。

四种主要传统对照为 `EKF_calibrated`、`IMM_EKF_calibrated`、`IMM_EKF_adaptive`、`IMM_EKF_mismatched`；NCLT另提供GPS保持与轮速/IMU航迹推算参考。它们属于新任务适配后的EKF/IMM-EKF，不等同于直接复现FilterNet文档里的成绩。

初始化不读取真值：合成任务从首个观测初始化；NL-UCM先将距离/方位转换为位置。NCLT从首个有效GPS初始化，其前面的数据被明确计数跳过；**源文件真值构造的initial_state没有写入处理版，也没有用于滤波**。

NCLT的NaN代表没有新GPS更新，此时只预测；不填零，不把上一条GPS重复用作新的独立观测。参考位置使用源包ground_truth（SLAM参考），不将RTK输入当成独立参考。此1Hz预处理包无法重新核验高频同步质量或完全独立于里程计的参考误差，结论须限于这个公开预处理任务。

## 命令

在 `experiments/` 下运行；相对路径以 `comparison_suite/` 为基准：

```bash
python benchmark.py datasets verify
# 全部14组传统对照；输出目录必须不存在
python benchmark.py datasets evaluate --output runs/provided_data_recheck
python benchmark.py datasets plot --output runs/provided_data_recheck
# 只跑一种数据
python benchmark.py datasets evaluate --family nclt --output runs/nclt_recheck
# 从源仓库重新转换到新位置（该步骤需要PyTorch读取.pt）
python benchmark.py datasets import --source /path/to/filternet --data runs/import_recheck
```

冻结的本轮结果：`releases/provided_datasets_20261211/reports/`，含逐轨迹JSON、汇总CSV、典型轨迹NPZ、300DPI PNG与PDF。指标为每条轨迹前两帧剔除后的多维RMSE，再对轨迹等权平均；NCLT只评价二维位置，单位m；Lorenz和NL-UCM为无量纲状态，不跨任务平均。失败数量始终保留；如有失败，成功子集均值不能单独用来宣称优越性。只有3个NCLT测试日期，不把帧数当作独立试验数。

## 后续接入自己的IMM-KN

未来有对应任务权重后，可以通过以下显式接口评测，不会自动训练或加载旧线性任务权重：

```bash
python benchmark.py datasets evaluate --family nclt \
  --factory candidates.my_sensor_immkn:build \
  --weights 'runs/trained/{dataset}/weights.pt' \
  --name IMM-KN-v1 --output runs/my_sensor_candidate
```

工厂为 `build(checkpoint,spec,device)`，返回 `predict(observations,controls=None)`。spec提供训练标定q/r、f/h及雅可比、模型假设、转移矩阵、维度与协议，不提供测试真值。输出 `(T,state_dim)`；NCLT用六维状态输出、只对其前两维位置评分。每条轨迹必须重置历史并满足因果性。`{dataset}` 替换为每档数据ID；权重文件必须存在。默认评测没有任何神经网络成绩，本轮也没有训练。
