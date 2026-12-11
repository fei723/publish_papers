# IMM-KalmanNet 论文与实验

本仓库将论文、当前 benchmark 与历史实验分开管理。后续优化 IMM-KN 时，以 **`IMM-KalmanNet/experiments/comparison_suite/`** 为唯一当前实验工作区；日常命令统一从 `experiments/benchmark.py` 进入。

| 位置 | 用途 |
|---|---|
| `IMM-KalmanNet/manuscript_springer/` | Springer 英文稿；本次目录重构未改论文及插图 |
| `IMM-KalmanNet/manuscript_zh/` | 中文稿 |
| `IMM-KalmanNet/experiments/README.md` | 当前实验地图与运行说明 |
| `IMM-KalmanNet/experiments/comparison_suite/` | 五类基线、IMM-KN 候选接口、固定输入与最新跑通结果 |
| `IMM-KalmanNet/experiments/legacy/` | 旧执行代码、旧权重和历史实验说明；不作为新 benchmark 默认入口 |
| `IMM-KalmanNet/experiments/artifacts/` | 历史冻结数据、权重、逐次结果与源码快照，原位置保留 |
| `IMM-KalmanNet/experiments/reports/` | 历史报告，原位置保留 |
| `IMM-KalmanNet/review/`、`revision/` | 审稿与研究修订记录 |

实验设计主文档：[论文核心实验框架](IMM-KalmanNet/experiments/EXPERIMENT_PLAN.md)。包含正文四组实验、消融选择、公平协议、NCLT缺测设计及执行清单。

## 快速入口

```bash
cd IMM-KalmanNet/experiments
python3 benchmark.py --help
python3 benchmark.py check       # 标准库核验，不要求安装 PyTorch
```

运行算法、测试及绘图前，在独立 Python 环境安装 `comparison_suite/requirements.txt`；PyTorch 需适合本机 CPU/CUDA。训练在 5090 上完成，Mac 可读取已保存的 PDF/PNG、数据与报告。

固定对照为 **Calibrated IMM、Adaptive IMM、Mismatched IMM、KalmanNet、Split-KalmanNet**。当前 Joint-QR 只作为探索性 IMM-KN 候选示例，不能自动等同于稿件中的旧模型。官方基线目前为单种子工程跑通结果，Split 的训练稳定性与正式多种子比较尚需完善；详细记录见 `comparison_suite/RESULTS.md`。FilterNet 未整合。

英文稿在 `manuscript_springer/` 下用 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`；中文稿在 `manuscript_zh/` 下用 `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_zh.tex`。

不要把历史实验、当前探索性结果与论文已引用结果混为一组。修改实验不自动同步正文；只有明确决定替换论文结果后再执行同步。

补充数据入口：`python3 IMM-KalmanNet/experiments/benchmark.py datasets --help`。已搬入来源可追溯的NCLT GPS/RTK、Lorenz多噪声与NL-UCM多噪声数据；只做数据接入和传统滤波验证，未整合FilterNet神经方法，未训练新网络。
