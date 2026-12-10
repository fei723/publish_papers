# -*- coding: utf-8 -*-
"""
IMM-KalmanNet CPU 验证脚本（macOS 无 CUDA 环境）

验证内容：
1. 12 个预训练网络权重可正常加载（Qmodel / Pmodel1-5 / Smodel1-5 / mumodel）
2. 传统 IMM-KF 在真实交通轨迹数据（RML-7 frenet.csv）上运行
3. IMM-KalmanNet（function.tst）在同一数据上运行
4. 对比两者位置 RMSE，验证 IMM-KalmanNet 有效性

用法：
    cd code/ch4_pose_estimation/imm_kalmannet
    ../../.venv/bin/python verify_cpu.py
"""

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

# ---------- CPU 适配：将 .cuda() 透明降级为 CPU（不修改原始代码） ----------
torch.Tensor.cuda = lambda self, *a, **kw: self
nn.Module.cuda = lambda self, *a, **kw: self

import pandas as pd

from function import Kalmanfiltertrad, IMMKalman, tst

# ---------- numpy 2.x 兼容：function.py 中 math.exp/math.pow 传入 1x1 矩阵 ----------
import function as _fn


class _MathShim:
    """将 1x1 numpy 矩阵自动降为标量，其余行为与 math 模块一致"""

    def __getattr__(self, name):
        return getattr(math, name)

    @staticmethod
    def exp(x):
        return math.exp(float(np.asarray(x).squeeze()))

    @staticmethod
    def pow(x, y):
        return math.pow(float(np.asarray(x).squeeze()), float(y))


_fn.math = _MathShim()

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
DATA_CSV = os.path.join(HERE, "data", "frenet.csv")

np.random.seed(42)
torch.manual_seed(42)

# ---------- 五个运动模型定义（与 parameters_tst.py 一致） ----------
w = 3.6
T = 1 / 30

A1 = np.eye(5)
A1[1][2] = T / w
A1[2][3] = w * T
A1[3][4] = 1

A2 = A1.copy()
A2[0][2] = -25 * T / w
A2[1][2] = 5 * T / w

A3 = A2.copy()
A3[0][2] = 25 * T / w
A3[1][2] = 5 * T / w

A4 = A2.copy()
A4[0][2] = 0.5 * math.sqrt(2) * T / w
A4[1][2] = 0.5 * math.sqrt(2) * T / w

A5 = A2.copy()
A5[0][2] = -0.5 * math.sqrt(2) * T / w
A5[1][2] = 0.5 * math.sqrt(2) * T / w

C1 = C2 = C3 = C4 = C5 = np.eye(5)[:-1, :]

p0 = np.eye(5)
u0 = np.array([0.6, 0.1, 0.1, 0.1, 0.1])

# ---------- 第 1 步：加载 12 个预训练网络 ----------
print("=" * 60)
print("[1/3] 加载 12 个预训练网络权重（map_location=cpu）")
t0 = time.time()


def load_model(name):
    m = torch.load(
        os.path.join(MODEL_DIR, name),
        map_location="cpu",
        weights_only=False,
    )
    m.eval()
    return m


modelQ = load_model("Qmodel.pkl")
modelP = [load_model(f"Pmodel{i}.pkl") for i in range(1, 6)]
modelS = [load_model(f"Smodel{i}.pkl") for i in range(1, 6)]
modelmu = load_model("mumodel.pkl")
print(f"    全部加载成功，用时 {time.time() - t0:.1f}s")

# ---------- 第 2 步：读取真实轨迹数据 ----------
print("[2/3] 读取 RML-7 frenet.csv 真实轨迹")
t0 = time.time()
df = pd.read_csv(DATA_CSV)
print(f"    共 {len(df)} 行，用时 {time.time() - t0:.1f}s")

# ---------- 第 3 步：对若干车辆轨迹运行 IMM-KF 与 IMM-KalmanNet ----------
VEHICLE_IDS = [1, 21, 25]  # 1 简单直行 / 21 含变道突变 / 25 常规
print(f"[3/3] 在 {len(VEHICLE_IDS)} 条轨迹上对比 IMM-KF 与 IMM-KalmanNet")

results = []
for vid in VEHICLE_IDS:
    fdf = df[df.iloc[:, 1] == vid]
    if len(fdf) < 10:
        print(f"    车辆 {vid}: 轨迹过短，跳过")
        continue

    X_set = fdf.to_numpy().T[4:8, :]  # 4 维观测状态
    L = X_set.shape[1]

    # 加速度差分辅助量（第 5 维状态）
    aux = np.zeros(L)
    for ii in range(1, L):
        aux[ii - 1] = X_set[3, ii] - X_set[3, ii - 1]
    aux[L - 1] = aux[L - 2]

    # 注入观测噪声
    r = np.random.rand() * 0.1
    R1 = np.eye(4) * r
    vk = np.random.multivariate_normal(np.zeros(4), R1, size=L).T
    Y_set = X_set + vk

    X_full = np.vstack([X_set, aux])  # 5 维真值
    x_0 = X_full[:, 0:2]
    Q1 = np.zeros(5)

    # ---- 传统 IMM-KF ----
    P_trans = np.random.dirichlet([1] * 5, size=5)  # 随机预设转移矩阵（体现先验缺失）
    filters = [
        Kalmanfiltertrad(A, C, Q1, R1, Y_set.reshape(4, L, 1), X_full[:, 0:1], p0)
        for A, C in [(A1, C1), (A2, C2), (A3, C3), (A4, C4), (A5, C5)]
    ]
    immkf = IMMKalman(P_trans, filters, u0.copy(), X_full[:, 0:1], p0, Y_set.reshape(4, L, 1))
    X_kf = np.zeros((5, L))
    X_kf[:, 0:1] = X_full[:, 0:1]
    for jj in range(L):
        X_kf[:, jj : jj + 1], _, _, _ = immkf.predict()

    # ---- IMM-KalmanNet ----
    u = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    t0 = time.time()
    X_kn, u_pre = tst(
        x_0, Y_set,
        modelQ, *modelP, *modelS, modelmu,
        u, A1, A2, A3, A4, A5, C1, C2, C3, C4, C5,
    )
    dt_kn = time.time() - t0

    # ---- 位置 RMSE（x、y 两维） ----
    def rmse(err):
        return float(np.sqrt(np.mean(err[0, :] ** 2 + err[1, :] ** 2)))

    rmse_meas = rmse(X_set[:2, :] - Y_set[:2, :])
    rmse_kf = rmse(X_full[:2, :] - X_kf[:2, :])
    rmse_kn = rmse(X_full[:2, :] - X_kn[:2, :])
    improve = (rmse_kf - rmse_kn) / rmse_kf * 100

    results.append((vid, L, rmse_meas, rmse_kf, rmse_kn, improve))
    print(
        f"    车辆 {vid:>3}（{L:>4} 步, KN耗时 {dt_kn:.1f}s）: "
        f"观测 RMSE={rmse_meas:.4f} | IMM-KF={rmse_kf:.4f} | "
        f"IMM-KalmanNet={rmse_kn:.4f} | 提升 {improve:+.1f}%"
    )

# ---------- 汇总 ----------
print("=" * 60)
if results:
    arr = np.array([[r[2], r[3], r[4]] for r in results])
    print("验证完成，平均位置 RMSE：")
    print(f"    观测噪声      : {arr[:, 0].mean():.4f} m")
    print(f"    传统 IMM-KF   : {arr[:, 1].mean():.4f} m")
    print(f"    IMM-KalmanNet : {arr[:, 2].mean():.4f} m")
    avg_imp = (arr[:, 1].mean() - arr[:, 2].mean()) / arr[:, 1].mean() * 100
    print(f"    平均提升      : {avg_imp:+.1f}%")
    print("环境与代码链路验证通过 ✓")
else:
    print("无有效轨迹，验证失败")
