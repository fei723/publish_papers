# Slash 最小无头仿真快照

保存实际控制器、闭链模型、平地场景及XML引用资源；assets.zip无损压缩，不删改碰撞几何、惯性或材质。运行时仅在临时目录解压资源，退出后清理；不依赖外部slash_robot_control路径，也不导入Tk GUI。必要来源及逐文件SHA见SOURCE.json。

```bash
python -m pip install mujoco numpy
python simulations/slash/generate.py --output /tmp/slash_new --counts 1 1 1 --duration 2
```

默认可生成训练30、验证6、测试30条，每条40秒，种子100/500/1000起；动力学500Hz，保存10Hz。重新生成的新数据写到独立目录，不覆盖现有benchmark。

当前快照来自本机的现有仿真版本。历史Mac仿真版本/控制参数未全部固定，因此不能承诺它逐位重建历史冻结轨迹；精确重跑现有滤波实验应使用datasets/core_v1/mujoco中的冻结状态。新生成数据如要作为新的正式实验，应重新检查划分、标定和全部baseline，而不是替换单个方法的输入。
