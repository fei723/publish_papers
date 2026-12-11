# Mari & Snidaro (2026)：EnsKNets / AttEnsKNets 重实现

论文：[Ensemble of KalmanNets with innovation-based attention for robust target tracking](https://www.sciencedirect.com/science/article/pii/S1566253525008395)，Information Fusion 127, 103777，DOI [10.1016/j.inffus.2025.103777](https://doi.org/10.1016/j.inffus.2025.103777)。参考正文§2–4、Fig.1/3/4、Eq.10–30与Table1；检索日期2026-12-11。

**状态：独立重实现，不是作者源码，也不是已复现原文表格成绩。** 未找到可核验的作者公开源码；原文Data availability为按请求提供数据，作者机构条目未附数据文件。当前生成器根据公开参数范围重新生成轨迹，所有未公开细节在protocol.json中显式记录。作者原数据/代码到位后才能核对完全相同的数值复现。

这是独立参考基线，不替换IMM-KN，不包含拟议创新，不修改论文。现有结构化IMM-KN开发训练保持运行。此处结果使用雷达风格新生成数据，**不能直接与CV/CT 20/8开发表的RMSE相比较**。

## 已实现部分

- 三个独立KalmanNet专家：CV、CT(+10°/s)、CT(−10°/s)，状态顺序[px,vx,py,vy]，笛卡尔位置观测。各专家保持自己的后验与GRU记忆，不把融合后状态广播回专家，也没有IMM交互混合。
- 专家为原论文指定的**配置1**：FC–ReLU–单GRU–FC–ReLU–FC，直接输出4×2增益。输入采用配置1常用F2/F4组合，宽度480/200/32。没有用本仓库TSP配置2的三GRU冒充配置1。该结构的公开参考：[KalmanNet arch1](https://github.com/KalmanNet/KBPT_TSP/blob/main/KalmanNet_nn.py)；这里是独立批处理重写，未导入该金融任务的改动。
- EnsKNets：专家后验拼接进入校正分支，原量测进入分类分支；独立双层LSTM(64)、dropout0.2；每专家四维校正、Softmax模式概率、加权融合。
- AttEnsKNets：按NIS计算注意力上下文，作为两个分支的输入。默认保留原文Eq13**正号Softmax(NIS)**，不默改。`--attention negative_half_nis`是单独的负半NIS解释，不得混称原式结果。
- loss：全状态平方误差/训练集等权专家基准误差 + 0.1×CE/log(3)，两项均在相同batch/time维平均。分母只在训练数据拟合，验证/测试不参与。
- 两阶段：三个专家AdamW，lr1e-4、wd1e-2、batch128、10epoch；冻结所选专家缓存其输出，两个集成分别AdamW lr5e-4、wd1e-2。冻结策略是作者未详述部分的显式假设，不声称原文做了相同处理。
- 按验证全状态MSE选专家，按归一化多任务验证loss选集成。整段因果递推，无真值初始化，无全轨迹时间轴归一化的信息泄漏。最初10帧不计指标。
- 独立冻结评估入口：AvgKalmanNets、EnsKNets、AttEnsKNets以及同一名义Q/R、论文给定转移矩阵的IMM；支持生成分布内/OOD、固定传感器噪声、配对缺测。

## 不能省略的复现歧义

1. **注意力符号。** Eq13写Softmax(正NIS)，但文字将其解释为关注更可能模型；一般高斯似然应偏好较小NIS。默认按打印式，负号仅作为显式解释选项，二者标签不能混用。当前没有加入logdet或其他自拟注意力项。
2. **CT矩阵。** 正文Eq26首行第四项打印为cos(ωdt)/ω，缺少标准协调转弯中的−1项，ω趋零时不收敛到CV。默认使用有物理极限的标准(cos−1)/ω，并在来源中标记；`--literal-ct`可重现打印式，两种设定不同，不根据测试成绩偷偷选其中一种。
3. **IN轴。** 作者未说明Instance Normalization的张量轴。这里在FC嵌入后对当前帧的特征轴做无仿射IN（等价无仿射LayerNorm），不沿整段未来时间轴归一化。这不是声称与作者原代码完全相同。
4. **专家实现与初始化。** F2/F4、专家宽度按公开配置1习惯设置；作者未给完整初始化。这里零初始隐藏状态、仅量测位置与零速度、名义协方差，并把增益输出层初始化为固定名义KF增益；集成校正头零初始化、概率头初始均匀。输出始终是直接学习K，没有加入拟议的残差增益创新。
5. **协方差。** 注意力用的S由名义Q/R及各专家Joseph递推得到，不把LSTM校正后的融合误差协方差说成已标定或已证明一致。
6. **数据。** 原数据不可用。此处用同一量级的独立轨迹：200帧、dt1s；50–150km初始距离、50–400m/s初速；每段固定转率、正/负符号标注模式；段间交替，切换时刻均匀无放回抽取且避开前后10帧。未公开的抽样分布是自述假设。按距离/方位加噪后直接转笛卡尔，不额外做未声明的去偏转换。
7. **缺测。** 初始量测保留；缺测时专家仅预测，GRU不吸收伪量测；plain分类分支用专家预测位置代替缺测输入；注意力NIS为0、上下文均匀。此为工程补足，非声称作者原源码如此实现。噪声对照保持同一真值轨迹，缺测对照同时提供相同固定噪声下Pd=1和Pd=0.8。
8. **指标。** 同时报位置/速度二维欧氏RMSE、每坐标RMS以及混合单位全状态RMS。原表的聚合定义不够明确；不能拿欧氏误差与按坐标平均的数值直接比较（二维相差√2）。

## 数据规模与启动

`protocol.json`固定三个运行配置：

| 配置 | 训练/验证 | 专家epoch | 集成epoch | 用途 |
|---|---:|---:|---:|---|
| smoke | 128/32 | 2 | 5 | GPU链路冒烟 |
| pilot | 2048/256 | 10 | 50 | 检查重实现能否训练 |
| paper_settings | 50000/5000 | 10 | 500 | 公布规模下重新生成数据的实验 |

论文规模配置的独立测试1000条在训练完成之后才由evaluate.py生成和评估，不参与选模；OOD采用400帧、4–8次切换、400–600m/s初速和±20°/s转率范围。原文还有未完全展开的噪声网格及若干外部对照，不能把已实现的两个网络称为复现了论文全部对照方法。

仓库根目录执行：

```bash
# 先pilot，通过有限性后自动接续paper_settings；不依赖SSH终端保活应由独立进程启动
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python IMM-KalmanNet/experiments/reproductions/mari_snidaro_2026/launch.py
python3 IMM-KalmanNet/experiments/reproductions/mari_snidaro_2026/status.py

# 单独一个配置，原输出目录不可覆盖
.venv/bin/python IMM-KalmanNet/experiments/reproductions/mari_snidaro_2026/run.py --profile pilot

# 负号解释须用独立目录/标签，不能当打印式复现
.venv/bin/python IMM-KalmanNet/experiments/reproductions/mari_snidaro_2026/run.py --profile pilot --attention negative_half_nis

# 结构检查
.venv/bin/python -m pytest IMM-KalmanNet/experiments/reproductions/mari_snidaro_2026/test_reimplementation.py -q
```

`runs/`被Git忽略，含数据、来源哈希、权重、训练日志、验证误差；队列每约30秒更新PNG(300DPI)/PDF训练图。原结果图风格不变。训练结束只代表完成预算，不代表复现原表或证明优于IMM；先查看完整验证与独立留出结果。
