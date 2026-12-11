# 四任务完整收敛对照与自动交付

本任务由用户明确要求：先推送GitHub，再启动完整训练和baseline对照，最终保存/上传结果并关机。旧论文和原图不改动。初始代码与数据已推送`experiment/exp1-cvct-20261211`；本次正式执行使用独立分支`experiment/core-comparison-20261211`及独立worktree，避免日常改动改变长时间实验。

## 固定协议

- CV/CT、MAGNI机器人、Slash MuJoCo、NCLT四组。
- KNet、Split、EnsKNets、结构化IMM-KN，各17/29/41三个种子，共48个训练任务。
- 六类baseline保留；NCLT额外EKF/DR。完整主测试、MAGNI外域、NCLT10/20/30s遮挡和RTK配对，共145个评测任务。
- 选模/收敛使用完整验证序列，不再只看前600帧；单名义模型也按完整验证选取。测试不参与训练、学习率或检查点选择。
- 训练batch16、窗口64、burn-in8，保持既有目标；每阶段至少2000更新，每250次完整验证。相对0.1%显著改善重置平台计数，连续8次平台且至少2次学习率减半后收敛。ReduceLROnPlateau patience2，最低1e-6。
- 每阶段30000更新为保护上限；达到上限未收敛不标记完成、不强行出成功结论。
- Ens逐专家预训练、冻结后融合，各阶段用相同停止规则；总计算量不同，不能称完全等预算。
- 精确恢复模型、优化器、调度器、NumPy/Torch/CUDA随机状态；已完成的专家阶段也恢复后续阶段的随机状态。
- 所有失败保留。训练失败继续其他任务，再上传诊断；不会用失败方法的随机权重伪装成对照。

## 状态、曲线与恢复

实际输出位置：`/home/robotx-2/ws_tianji_sharpa/output/immkn_full_20261211`。

```bash
python IMM-KalmanNet/experiments/development/core_full/status.py \
  --run-root /home/robotx-2/ws_tianji_sharpa/output/immkn_full_20261211
```

TensorBoard绑定127.0.0.1，自动选择6006起的空闲端口，URL写入status.json。训练曲线PNG/PDF每约60秒更新；原论文配色和衬线字体保持。训练loss/完整验证RMSE/学习率全部记录，数值为实际日志，不制造曲线。每阶段loss.jsonl、training.json、convergence.json、last_training.pt和weights.pt分别用于明细、验证、停止、断点和选中权重。

恢复应在同一隔离worktree运行`supervise.py --resume --run-root <原输出>`，源代码和配置不一致会拒绝复用。手动停止可创建输出目录的`STOP_REQUEST`文件；只终止本任务子进程，不停止其他服务，不关机。恢复前删除该标记。

## 最终结果与GitHub

评测只用CPU单线程完整因果前向。结果表包括位置/速度RMSE、训练种子标准差、失败次数和实际耗时。分布以独立轨迹、原记录或日期为单位，不把噪声/片段重复当独立采集；NCLT只有3日期时显示散点而不是密度图。生成新的PNG300DPI/PDF、CSV/JSON和loss图。

完成结果归档到`comparison_suite/releases/core_full_complete_<timestamp>`，包含选中权重、协议、loss、全评测行、图和汇总；优化器缓存和TensorBoard大日志留本机。上传后用`git ls-remote`核验目标分支实际SHA，失败不强推。不改变论文主分支。

## 关机前提和一次性系统配置

本机`sudo -n`需要密码，logind返回`CanPowerOff=challenge`。这是操作系统权限问题；无需在聊天中提供密码。在5090本机终端执行以下命令可启用仅等待本任务完成标记的root服务：

```bash
bash IMM-KalmanNet/experiments/development/core_full/enable_poweroff.sh \
  /home/robotx-2/ws_tianji_sharpa/output/immkn_full_20261211
```

脚本会在本机终端请求sudo认证；root运行的是固定等待/关机命令，不执行实验生成的代码。取消该关机等待：`sudo systemctl stop immkn-experiment-poweroff`。

只有48训练任务都满足收敛规则、145评测任务全部无数值失败、结果归档及GitHub推送核验成功后才创建`SHUTDOWN_READY`。该root服务随后关机。如果没有配置权限，实验仍正常运行并上传，最后状态为`complete_awaiting_poweroff_permission`，保持开机；不会谎报已经关机。
