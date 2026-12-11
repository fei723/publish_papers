# 实验数据的精简管理

`core_v1/` 是四组实验的最小必需输入；`thor_magni_robot_v1/` 是另行提取的机器人完整记录，且包含核心实验实际使用的 `benchmark/`。

- CV/CT：保存固定先验、种子与生成配置，不重复保存可生成的大矩阵。
- THÖR-MAGNI：完整保存52份DARKO_Robot录制的时间、位置、旋转、有效掩码；另保留原36/18/16＋59片段协议。52份录制来自同一机器人，不能说成52台机器人。
- Slash MuJoCo：只保存原30/6/30条估计层状态与指令类别，500Hz日志、渲染图和重复观测不放进运行输入。
- NCLT：每日期只保存一份参考、航向和控制，GPS/RTK两列配对保存；缺测原样保留。删除的是新子集中的冗余字段，历史归档不变。

不降精度、不平滑、不插值，不按实验结果挑数据。原观测噪声仍由固定种子生成。300条轨迹的状态和已有模式字段与原输入逐字节一致。

```bash
python datasets/tools/verify_core.py
python datasets/tools/verify_core.py --full-robot
python export_minimal.py --output /tmp/immkn_minimal
# 可选携带52份完整机器人原频率位姿
python export_minimal.py --include-full-robot --output /tmp/immkn_with_full_robot
```

`export_minimal.py`复制独立可运行的代码与必要数据，不含原始大包、无关数据、旧权重、历史结果、虚拟环境和Git历史。它不会删除主仓库历史，因此旧仓库的Git历史体积不会因此自动减小。可对导出目录单独建仓库管理，或用它作论文复现附件。

完整机器人来源：https://zenodo.org/records/13865754 。原始ZIP SHA256、逐成员CRC和原文件名保存在机器人manifest中。没有将行人眼镜IMU或单反光点数据当机器人传感器。上游预处理数据来源及代码版本见各source.json和comparison_suite/SOURCES.json。

实际规模：52份完整机器人记录共1,266,060帧；含实验子集的机器人目录约49.96MB。核心目录约8.91MB，另引用其中约1.4MB机器人实验子集；独立运行包（含仿真资源）约17.74MB。单位为十进制MB，文件系统显示MiB时略小。
