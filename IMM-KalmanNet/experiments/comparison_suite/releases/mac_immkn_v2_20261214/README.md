# Mac IMM-KN v2 训练流程与选中产物归档

包含4数据×3种子的最新distill和finetuned权重、训练/评测记录，以及两种神经对照的选中权重和经典原始评测。当前实现的预算/增广/highD先验问题保留并明确记录；本次不更改算法、不重跑训练、不替换已有结果。中文论文草稿未纳入本次实验提交。

流程见source/docs/IMMKN_V2_WORKFLOW.md；SOURCE_INDEX.json保存原路径和SHA256；CHECKPOINTS.json列选模信息；DATA_IDENTITY.json固定标定与数据身份，highD30/100两个先验分别保存。所有复制均为字节一致，权重以CPU方式核验有限。

恢复到runs：`python scripts/restore_immkn_v2_release.py --release releases/mac_immkn_v2_20261214`。相同文件跳过，不同文件拒绝覆盖；不会启动训练。新实验请使用新输出目录。
