# 历史执行工作区

本目录整体迁移自原 `experiments/` 中的旧脚本、权重目录、revision、THOR 与 THOR-MAGNI 实验。保留原有模块名和相对布局，便于加载旧 pickle 权重及复现历史版本。不要将这里的旧 `train.py`、`tst.py`、`new_test.py` 当作当前 benchmark 入口。

- 新流程：返回上级，使用 `python3 benchmark.py --help`。
- 历史说明：`REPRODUCE_REVISION.txt`、`README_window.md`、`EXPERIMENT_NOTES.md`。
- 历史命令须先 `cd IMM-KalmanNet/experiments/legacy`；原命令中相对 artifacts、reports、data、runs 的路径可继续通过内部链接访问。
- artifacts/reports 共享上级的原归档，不复制、不修改冻结内容。data/runs 为可选运行目录，初始不存在是正常情况。
- 三个历史绘图脚本的 `--sync-manuscripts` 目标已经按新增目录层级修正；本次未调用同步、未更改论文图表。
- MuJoCo 轨迹生成等旧脚本依赖仓库外的机器人模拟器；其历史外部路径原样保留，复现时需按实际环境配置。

旧权重不能与新候选默默混用。需要复现旧成绩时，先确认归档日期、协议、估计频率及初始化约定。
