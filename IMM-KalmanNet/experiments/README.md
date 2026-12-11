# 实验工作区

论文实验规划见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)：四组正文实验＋可选扩展，区分当前结果与待实施项目。

当前唯一主入口是 `benchmark.py`，不再在本层堆放训练脚本和模型目录。

```text
experiments/
├── benchmark.py                  统一命令入口
├── comparison_suite/             当前 benchmark，自包含、可复制到其他机器
│   ├── candidates/               自己的 IMM-KN 候选；日常优化位置
│   ├── configs/methods.json       六类固定对照与候选注册信息
│   ├── adapters/                 官方基线的任务/设备适配
│   ├── vendor/                   官方原始源码，保持不改
│   ├── inputs/                   固定数据、划分与原观测协议
│   ├── reference_code/           旧实现的只读兼容快照
│   ├── references/               冻结候选权重及原结果
│   ├── tests/                    适配一致性、因果性、入口兼容测试
│   ├── runs/                     新训练/评测输出，Git忽略
│   ├── reports/                  当前报告；重绘建议写入新目录
│   └── releases/                 冻结结果、选中权重及图表
├── legacy/                       旧执行代码、模型与说明，保留相对布局
├── artifacts/                    历史冻结归档，不移动、不改内部路径
└── reports/                      历史报告，不与当前报告混用
```

## 常用命令

在本 `experiments/` 目录执行。**转发给算法脚本的相对路径以 `comparison_suite/` 为基准**；输出绝对路径可避免歧义。

```bash
python3 benchmark.py check
python3 benchmark.py tests -q
python3 benchmark.py verify
# 仅重绘，不训练、不更新论文
python3 benchmark.py report --output /tmp/imm_benchmark_figures
# 5090重新运行单种子流程（不覆盖已有完成权重）
python3 benchmark.py pilot
# 单独训练/评测
python3 benchmark.py train --dataset cvct --method knet --seed 29
python3 benchmark.py evaluate --dataset cvct --method knet --seed 29
```

`comparison_suite/README.md` 保留各阶段的直接调用方式；单独复制该目录仍能运行。`check` 只用标准库；其他命令需安装该目录的 `requirements.txt`。旧源码快照有历史 CPU 补丁，统一入口会隔离其对当前模型的影响。

## 优化自己的 IMM-KN

在 `comparison_suite/candidates/新版本名/` 添加实现，提供 `build(checkpoint, spec, device) -> predict(observations)`。候选只能读取当前与历史观测，真实状态仅用于离线训练损失和评测。不得随候选版本变更固定对照、测试划分、噪声种子或初始化。参见 `candidates/README.md`。

```bash
python3 benchmark.py candidate --dataset rml \
  --factory candidates.joint_qr.adapter:build \
  --checkpoint references/joint_qr/models/rml_seed17/weights.pt \
  --output runs/my_candidate/rml
```

三个数据集分别评测完后：

```bash
python3 benchmark.py report --candidate-root runs/my_candidate \
  --candidate-label IMM-KN-v2 --output /tmp/immkn_v2_figures
```

## 归档边界

- 原有冻结归档和论文文件保持原位；不要为了“去重”删除其中的源码快照。
- `legacy/artifacts`、`legacy/reports` 是内部链接，访问同一份历史归档，未复制大数据。
- `legacy/data`、`legacy/runs` 也为内部链接；未下载旧原始数据/未产生运行时，它们可以暂时无目标目录。旧脚本命令在 `legacy/` 下执行。
- 历史模拟器生成脚本仍依赖其原项目，迁移并不意味着补齐外部模拟器。
- 当前冻结版本的整体清单为 `comparison_suite/SHA256.json`；`FROZEN_SHA256.json` 专门核验固定源码/输入/权重/结果，允许日常修改自己的候选。`benchmark.py check --all` 额外核验本次重构检查点的活跃文件。

## Lorenz 非线性补充任务

新增入口 `python3 benchmark.py lorenz --help`。生成协议、传统IMM-EKF对照及神经适配说明见 `comparison_suite/tasks/lorenz/README.md`。已提供独立完整轨迹数据和传统滤波验证；不训练神经网络，不改变原线性任务，也不计算不存在的运动模式准确率。

## 搬入的公开/合成数据

`python3 benchmark.py datasets --help` 管理 FilterNet 仓库提供的 NCLT GPS/RTK、Lorenz 5档、NL-UCM 7档数据。原始提供文件与修正时间对齐的NPZ分开保存；说明在 `comparison_suite/tasks/sensor_datasets/README.md`。本轮只跑传统对照，结果与自建RK4 Lorenz分开归档。

## 独立论文重实现

[Mari & Snidaro 2026：EnsKNets / AttEnsKNets](reproductions/mari_snidaro_2026/README.md) 单独保存论文结构、参数、假设、两阶段训练及留出评估；不替换IMM-KN。当前为按公开描述的重实现，作者源码和原始数据尚不可用，不能称为完全相同数值复现。

普通 EnsKNets 已注册为第六类 baseline；训练、验证和测试入口及已完成结果见 [接入说明](comparison_suite/docs/ENSKNETS.md)。原冻结五方法历史报告保持原样，不自动填入未完成的结果。

最新正文实验配置为 **CV/CT、THÖR-MAGNI机器人、Slash MuJoCo、NCLT**，见[四组实验与统一命令](comparison_suite/docs/CORE_EXPERIMENTS.md)。`core`负责单项、`core-batch`负责分阶段队列、`core-summary`生成汇总表。正式训练和测试分开执行。

四任务运行数据已精简并独立管理，见[datasets/README.md](datasets/README.md)。可用`python export_minimal.py --output /tmp/immkn_minimal`导出约17.7MB的独立运行包，包含必需数据、baseline、IMM-KN及无头Slash仿真代码。完整52条机器人原频率记录另存，不强制随最小包导出。
