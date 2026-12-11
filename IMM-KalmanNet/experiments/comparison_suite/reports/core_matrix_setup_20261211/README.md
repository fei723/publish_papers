# 四任务配置与适配检查

四组数据：CV/CT、THÖR-MAGNI机器人、Slash MuJoCo平面运动、NCLT。

- 43项测试通过；测试日志见tests.txt。
- 38项最小端到端检查全部通过：4任务×7方法，NCLT额外EKF/DR，4种神经方法各自的20s遮挡和RTK输入检查。
- 神经检查仅1次更新、2条验证序列前64帧；不是收敛结果，不用于排名或论文性能结论。
- 没有启动48项正式训练，没有正式测试集性能评测；旧权重与论文未覆盖。
- audit.json保存实际数据划分、记录级分组与运动诊断；plan.json为48个神经训练任务和14个传统评测任务的清单。
- status.json和logs/可核对每项检查。无意义的单步检查权重未提交。

配置及正式命令见../../docs/CORE_EXPERIMENTS.md。可用 `python experiments/benchmark.py core-check --output /tmp/new_core_check --device cuda` 重做接口检查。
