# IMM-KN 候选实现

只在这里开发新候选；五类 baseline、固定数据与冻结结果不随候选变动。`configs/methods.json` 记录正式对照与可用示例。

`joint_qr/adapter.py` 包装原有探索性 Q/R 学习权重，网络、滤波递推和结果均未更改。为兼容已发出的命令，根目录 `candidate_jointqr.py` 仍可导入同一个 `build`。

## 新版本约定

```text
candidates/my_immkn_v1/
├── __init__.py
├── adapter.py      build(checkpoint, spec, device='cpu')
├── model.py        网络与滤波实现
├── train.py        仅用训练集训练、验证集选模
└── config.json     架构、损失、训练种子与训练预算
```

工厂返回 `predict(observations)`，输入形状 `(T, observation_dim)`，输出 `(T, state_dim)`。每条轨迹必须重置隐藏状态，只能使用当前及过去观测。接口不提供测试真值。初始化、前两帧剔除及位置维度以固定协议为准。

训练权重和日志写 `runs/my_immkn_v1/<dataset>/seed_<seed>/`；不要提交训练缓存，也不要直接覆盖已冻结权重。新候选需先进行同数据同权重复核与因果性检查，再增加多种子试验。输出及正文只使用真实跑出的指标，不把工程跑通结果作为最终性能结论。
