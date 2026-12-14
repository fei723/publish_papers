# IMM-KN v2 NCLT快速验证适配

从`comparison_suite`执行（5090使用仓库根venv）：

```bash
../../../.venv/bin/python -m candidates.immkn_nclt_v2.test_contract
../../../.venv/bin/python -u -m candidates.immkn_nclt_v2.run \
  --output /tmp/immkn_v2_nclt_seed17 \
  --seed 17 --distill-steps 100 --updates 100 --threads 1
```

输出目录拒绝覆盖。先蒸馏Q/P/S/mu共8个头，再全头闭环微调，包含step0选模。记录训练loss与验证曲线、权重、固定输入/先验、逐日期结果及PNG/PDF图。测试不参与选模。

保留原v2网络/接口，通过独立`model.py`接入实测控制和GPS有效性掩码，不修改冻结候选。原始v2只支持无缺测位置输入，不直接拿CVCT权重跨6维NCLT使用；本适配重新训练。

预测为`x_k=A x_(k-1)+b(u_k,scale)`，3个scale为0.9/1.0/1.1；状态顺序为位置x/y、速度x/y、实测航向、实测角速度。给定外部测量航向后是仿射系统，不能描述成原始IMU导航或非线性状态航向EKF。缺测使用预测位置、预测协方差、模式先验；不使用 held_gps 作新的独立观测。GRU在失观帧冻结。

`data.py`使用已经打包的真实GPS/RTK和轮速/IMU预处理数据。没有人工位置加噪，真值只用于训练监督/离线标定/指标。初始化采用观测位置和实测运动。与原v2一致采用前两帧暖启动，所有本快速版对照相同，误差从第三帧算。

快速版是单种子小预算，不是论文最终结果。验证选模目前使用2个日期开头各256帧；正式版应使用完整验证或预先冻结代表片段，核验收敛并增加17/29/41。正式六方法协议见`docs/IMMKN_V2_CORE_PROTOCOL.md`。

## 六方法三种子统一对照（2026-12-14已启动）

当前输出：`/home/robotx-2/ws_tianji_sharpa/output/nclt_v2_six_methods_20261214`。

```bash
# 在comparison_suite目录查看实际训练/排队进度
../../../.venv/bin/python -m candidates.immkn_nclt_v2.matrix_supervise status \
  --output /home/robotx-2/ws_tianji_sharpa/output/nclt_v2_six_methods_20261214
# 可在运行中生成当前部分结果报告；未完成方法不填为完整成绩
../../../.venv/bin/python -m candidates.immkn_nclt_v2.matrix_report \
  /home/robotx-2/ws_tianji_sharpa/output/nclt_v2_six_methods_20261214
```

新实验独立于上一轮seed17小预算结果，采用完整2个验证日期选模、相同观测与随机批次采样规则；KalmanNet/Split/v2各17/29/41种子，三种传统IMM各一次确定性评测。神经方法训练上限3000更新，至少600更新，之后连续6次验证无0.1%相对改善才以验证平台期停止；每100更新验证。达到上限与达到平台期分别记录。v2另有8头各1200步蒸馏，不能声称与单模型相同总算力预算。

Split保留官方网络、增益分解和逐步状态detach，两个参数组逐步交替更新；为统一任务，使用与其他方法相同的位置MSE，替代官方示例的全状态Huber。这是作者网络的任务适配，不直接复现原论文成绩。各方法学习率、参数量、源码/数据哈希、初始化、失败及停止标准都保存在各job的`protocol.json`。

五种完整测试条件：普通GPS、固定10/20/30秒缺测、同日RTK输入敏感性；同一校准与输入掩码。测试此前已在探索中查看，不能称未经查看的盲测。

运行在5090主机，数值递归沿用CPU，3个低优先级单线程worker；不抢占当前机器的机器人GPU推理。监督器后台持续运行，结束后自动生成汇总JSON、中文报告和PNG/PDF曲线，不自动关机或改论文。不要在任务运行时改动训练源文件，源码快照位于输出的`source_snapshot/`。

### FP64 滤波微调复跑

用前一轮三个种子的 `distill.pt` 恢复第二阶段。网络保持 FP32，滤波矩阵与梯度范数使用 FP64。协方差的特征值下限和前向公式保持一致，反向使用谱矩阵函数的差商处理重根。验证集仍使用两个完整日期。

```bash
../../../.venv/bin/python -m candidates.immkn_nclt_v2.retry_finetune \
  --previous /path/to/nclt_v2_six_methods_20261214 \
  --output /path/to/new_nclt_finetune_run
```

各训练目录下，`distill_only` 为蒸馏消融，`distill_finetuned` 为最佳正步数微调权重的评测，顶层条件目录记录允许选择第 0 步的最佳方案。两个版本的权重均按验证集选择。若微调未改善验证指标，总体最佳仍可为第 0 步，同时单独报告微调模型结果。两组验证成绩及选中步数记录于 `training_summary.json`。
