# -*- coding: utf-8 -*-
"""
CV-CT 混合运动仿真核心模块（论文实验 A）

复用原 IMM_net 仓库的实现约定：
- 网络结构直接复用 function.py 的 GRUModelQ / GRUModelP / GRUModelS / Modelmu
- 传统 IMM-KF 直接复用 function.py 的 Kalmanfiltertrad / IMMKalman（本身对模型数通用）
- 轨迹生成、网络输入特征与训练标签的定义与仓库 generatetrain / generatetst /
  trainQ / trainP / trainS / trainmu 保持一致，仅将硬编码的 5 模型推广为任意 n 模型

与 RML 实验的区别：状态 4 维 [x, vx, y, vy]、观测 2 维 [x, y]、模型数 n=2，
因此预训练权重不可复用，需针对 CV-CT 单独训练。
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn

# ---------- CPU 适配（与其余脚本一致） ----------
torch.Tensor.cuda = lambda self, *a, **kw: self
nn.Module.cuda = lambda self, *a, **kw: self

from function import (
    GRUModelQ,
    GRUModelP,
    GRUModelS,
    Modelmu,
    Kalmanfiltertrad,
    IMMKalman,
)

# ================================================================
# 论文实验 A 的仿真参数
# ================================================================
T_SIM = 1.0          # 采样周期 1s（论文观测时长 2500s → 2500 步）
OMEGA = 0.04         # CT 模型转弯角速度
L_SIM = 2500         # 单次实验步数
P_SWITCH = 0.1       # 每秒模态切换概率 10%
Q_MAX = 1.0          # 过程噪声系数 q ∈ (0, 1)
R_MIN, R_MAX = 100.0, 200.0  # 观测噪声系数 r ∈ (100, 200)
POS_LO, POS_HI = 1000.0, 3000.0  # 初始位置区间
VEL_LO, VEL_HI = 0.0, 15.0       # 初始速度区间

N_STATE = 4          # 状态维度 [x, vx, y, vy]
N_OBS = 2            # 观测维度 [x, y]


def make_models(T=T_SIM, omega=OMEGA):
    """构造 CV 与 CT 两个运动模型的状态转移矩阵与观测矩阵"""
    # CV：匀速直线
    A_cv = np.array([
        [1.0, T,   0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, T  ],
        [0.0, 0.0, 0.0, 1.0],
    ])

    # CT：匀速转弯（标准协调转弯模型）
    s, c = math.sin(omega * T), math.cos(omega * T)
    A_ct = np.array([
        [1.0, s / omega,       0.0, -(1.0 - c) / omega],
        [0.0, c,               0.0, -s               ],
        [0.0, (1.0 - c) / omega, 1.0, s / omega       ],
        [0.0, s,               0.0, c                ],
    ])

    # 仅观测位置
    C = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    return [A_cv, A_ct], [C, C]


def rand_init_state(rng):
    """按论文设定随机生成初始状态：位置 U[1000,3000]，速度 U[0,15]"""
    return np.array([
        rng.uniform(POS_LO, POS_HI),
        rng.uniform(VEL_LO, VEL_HI),
        rng.uniform(POS_LO, POS_HI),
        rng.uniform(VEL_LO, VEL_HI),
    ]).reshape(N_STATE, 1)


def gen_switching_traj(A_list, C_list, L, rng, q=None, r=None):
    """
    生成含模态切换的轨迹（对应仓库 generatetst 的作用）

    目标初始运行于 CV 模型，每步以 P_SWITCH 概率切换模态。

    返回：X 真值(ns,L)、Y 观测(m,L)、mode 模态序列(L,)、Q/R 样本协方差、q/r 真值
    """
    ns, m = N_STATE, N_OBS
    if q is None:
        q = rng.random() * Q_MAX
    if r is None:
        r = R_MIN + rng.random() * (R_MAX - R_MIN)

    Q_true = np.eye(ns) * q
    R_true = np.eye(m) * r
    wk = rng.multivariate_normal(np.zeros(ns), Q_true, size=L).T
    vk = rng.multivariate_normal(np.zeros(m), R_true, size=L).T

    X = np.zeros((ns, L))
    Y = np.zeros((m, L))
    mode = np.zeros(L, dtype=int)

    X[:, 0:1] = rand_init_state(rng)
    Y[:, 0:1] = C_list[0] @ X[:, 0:1] + vk[:, 0:1]
    cur = 0  # 起始为 CV

    for k in range(1, L):
        if rng.random() < P_SWITCH:                      # 10%/s 切换模态
            cur = 1 - cur
        mode[k] = cur
        X[:, k:k + 1] = A_list[cur] @ X[:, k - 1:k] + wk[:, k:k + 1]
        Y[:, k:k + 1] = C_list[cur] @ X[:, k:k + 1] + vk[:, k:k + 1]

    return X, Y, mode, np.cov(wk), np.cov(vk), q, r


def gen_pure_traj_with_kf(A, C, L, rng):
    """
    生成单一模型轨迹并同步跑标准 KF，采集 P / S 标签
    （对应仓库 generatetrain：标签由标准卡尔曼递推产生）

    返回：X, Y, P_set(ns²,L), S_set(m²,L), Q 样本协方差
    """
    ns, m = N_STATE, N_OBS
    q = rng.random() * Q_MAX
    r = R_MIN + rng.random() * (R_MAX - R_MIN)
    Q_true = np.eye(ns) * q
    R_true = np.eye(m) * r
    wk = rng.multivariate_normal(np.zeros(ns), Q_true, size=L).T
    vk = rng.multivariate_normal(np.zeros(m), R_true, size=L).T

    X = np.zeros((ns, L))
    Y = np.zeros((m, L))
    X[:, 0:1] = rand_init_state(rng)
    Y[:, 0:1] = C @ X[:, 0:1] + vk[:, 0:1]
    for k in range(1, L):
        X[:, k:k + 1] = A @ X[:, k - 1:k] + wk[:, k:k + 1]
        Y[:, k:k + 1] = C @ X[:, k:k + 1] + vk[:, k:k + 1]

    # 标准 KF 递推，采集预测协方差 P 与新息协方差 S
    P_set = np.zeros((ns * ns, L))
    S_set = np.zeros((m * m, L))
    P_k = np.eye(ns)
    x_k = X[:, 0:1].copy()
    for k in range(1, L):
        P_pre = A @ P_k @ A.T + Q_true
        S_k = C @ P_pre @ C.T + R_true
        H_k = P_pre @ C.T @ np.linalg.inv(S_k)
        x_k = A @ x_k + H_k @ (Y[:, k:k + 1] - C @ A @ x_k)
        P_k = (np.eye(ns) - H_k @ C) @ P_pre
        P_set[:, k] = P_pre.flatten()
        S_set[:, k] = S_k.flatten()

    return X, Y, P_set, S_set, np.cov(wk)


# ================================================================
# 训练数据构建（特征/标签定义与仓库 trainQ/trainP/trainS/trainmu 一致）
# ================================================================
def build_Q_dataset(trajs, A_list):
    """Q 网络：输入 = 状态演化残差 x(k-1) - A_mode @ x(k-2)，标签 = Q 样本协方差"""
    feats, tgts = [], []
    for X, _, mode, Qc, _, _, _ in trajs:
        L = X.shape[1]
        for k in range(2, L):
            A = A_list[mode[k - 2]]
            feats.append(X[:, k - 1] - A @ X[:, k - 2])
            tgts.append(Qc.flatten())
    return np.array(feats), np.array(tgts)


def build_P_dataset(pure_trajs):
    """P 网络：输入 = [状态更新差分, Q]，标签 = 预测协方差 P"""
    feats, tgts = [], []
    for X, _, P_set, _, Qc in pure_trajs:
        L = X.shape[1]
        qf = Qc.flatten()
        for k in range(2, L):
            feats.append(np.concatenate([X[:, k - 1] - X[:, k - 2], qf]))
            tgts.append(P_set[:, k])
    return np.array(feats), np.array(tgts)


def build_S_dataset(pure_trajs, A, C):
    """S 网络：输入 = [P, 新息, 观测差分]，标签 = 新息协方差 S"""
    feats, tgts = [], []
    for X, Y, P_set, S_set, _ in pure_trajs:
        L = X.shape[1]
        for k in range(2, L):
            innov = Y[:, k] - C @ A @ X[:, k - 1]
            dy = Y[:, k] - Y[:, k - 1]
            feats.append(np.concatenate([P_set[:, k], innov, dy]))
            tgts.append(S_set[:, k])
    return np.array(feats), np.array(tgts)


def build_mu_dataset(trajs, A_list, C_list, P_true, rng):
    """
    mu 网络：输入 = 上一时刻模型后验概率 u(k-1)，标签 = 预归一化混合概率 P[i,j]*u[i]

    标签由「已知精确参数的传统 IMM-KF」运行结果产生（对应仓库 parameters_tst 中
    注释块采集 u_set / mu_set 的做法）
    """
    n = len(A_list)
    ns = N_STATE
    feats, tgts = [], []
    for X, Y, _, _, _, q, r in trajs:
        L = X.shape[1]
        Q_true = np.eye(ns) * q
        R_true = np.eye(N_OBS) * r
        p0 = np.eye(ns)
        Y3 = Y.reshape(N_OBS, L, 1)
        filters = [
            Kalmanfiltertrad(A_list[j], C_list[j], Q_true, R_true, Y3, X[:, 0:1], p0)
            for j in range(n)
        ]
        u0 = np.ones(n) / n
        imm = IMMKalman(P_true, filters, u0, X[:, 0:1], p0, Y3)
        u_hist = np.zeros((n, L))
        mu_hist = np.zeros((n * n, L))
        u_hist[:, 0] = u0
        for k in range(1, L):
            _, u_k, mu1, _ = imm.predict()
            u_hist[:, k] = np.asarray(u_k).ravel()
            mu_hist[:, k] = mu1
        for k in range(1, L):
            feats.append(u_hist[:, k - 1])
            tgts.append(mu_hist[:, k])
    return np.array(feats), np.array(tgts)


# ================================================================
# 通用训练器（保持仓库的网络结构与 MSE+Adam，改为批量向量化以加速 CPU 训练）
# ================================================================
def fit_net(model, feats, tgts, epochs=1500, batch_size=256, lr=1e-3, tag=""):
    """训练单个网络；标签按 95 分位数自适应归一化，返回 (model, scale)"""
    scale = float(np.percentile(np.abs(tgts), 95))
    if scale <= 0 or not np.isfinite(scale):
        scale = 1.0

    Xt = torch.tensor(feats, dtype=torch.float32).unsqueeze(1)  # (N,1,in)
    Yt = torch.tensor(tgts / scale, dtype=torch.float32)        # (N,out)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    N = Xt.shape[0]
    model.train()
    for ep in range(epochs):
        idx = torch.randint(0, N, (min(batch_size, N),))
        loss = lossf(model(Xt[idx]), Yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % 500 == 0:
            print(f"      {tag} epoch {ep + 1}/{epochs}  loss={loss.item():.5f}")
    model.eval()
    return model, scale


# ================================================================
# IMM-KalmanNet 推理（将仓库 tst() 的 5 模型硬编码推广为任意 n 模型）
# ================================================================
def imm_kn_filter(Y, x0, A_list, C_list, nets, scales, u_init=None):
    """
    无先验自适应 IMM-KalmanNet 滤波

    参数：
        Y      : 观测序列 (m, L)
        x0     : 前两步初始状态 (ns, 2)
        nets   : dict(Q=..., P=[n 个], S=[n 个], mu=...)
        scales : dict(Q=..., P=[n 个], S=[n 个], mu=...) 训练时的标签缩放
    返回：
        X_out (ns, L) 融合状态估计、u_hist (n, L) 模型后验概率
    """
    n = len(A_list)
    ns, m = x0.shape[0], Y.shape[0]
    L = Y.shape[1]

    modelQ, modelmu = nets["Q"], nets["mu"]
    modelP, modelS = nets["P"], nets["S"]
    sQ, smu = scales["Q"], scales["mu"]
    sP, sS = scales["P"], scales["S"]

    def infer(model, vec, sc):
        t = torch.tensor(np.asarray(vec, dtype=np.float32).reshape(1, 1, -1))
        with torch.no_grad():
            return model(t).numpy().ravel() * sc

    X_out = np.zeros((ns, L))
    X_out[:, 0:2] = x0
    # 各模型的独立状态轨迹
    X_m = [np.zeros((ns, L)) for _ in range(n)]
    for j in range(n):
        X_m[j][:, 0] = x0[:, 0]
        X_m[j][:, 1] = A_list[j] @ x0[:, 0]

    X_pre = [x0[:, 1:2].copy() for _ in range(n)]
    u = np.ones(n) / n if u_init is None else np.asarray(u_init, float).copy()
    u_hist = np.zeros((n, L))
    u_hist[:, 0] = u
    u_hist[:, 1] = u

    eps = 1e-12
    for k in range(2, L):
        # ---- 1) 转移概率学习单元：输出预归一化混合概率矩阵 ----
        D = infer(modelmu, u, smu).reshape(n, n)
        D = np.clip(D, eps, None)
        c_bar = D.sum(axis=0)                 # 模型预测概率（列和）
        mu_ij = D / np.clip(c_bar, eps, None)  # 交互置信度（列归一化）

        # ---- 2) 过程噪声学习单元 ----
        pred_mix = np.zeros(ns)
        for j in range(n):
            pred_mix += (A_list[j] @ X_out[:, k - 2]) * u_hist[j, k - 2]
        q_vec = infer(modelQ, X_out[:, k - 1] - pred_mix, sQ)

        # ---- 3) 子模型交互输入融合 ----
        X0 = []
        for j in range(n):
            xj = np.zeros((ns, 1))
            for i in range(n):
                xj += X_pre[i] * mu_ij[i, j]
            X0.append(xj)

        # ---- 4) 各模型并行：P/S 学习 → 增益 → 状态更新 → 似然 ----
        a = np.zeros(n)
        for j in range(n):
            dx = (X0[j].ravel() - X_m[j][:, k - 2])
            P_j = infer(modelP[j], np.concatenate([dx, q_vec]), sP[j]).reshape(ns, ns)

            innov = (Y[:, k:k + 1] - C_list[j] @ A_list[j] @ X0[j])
            dy = Y[:, k] - Y[:, k - 1]
            S_j = infer(
                modelS[j],
                np.concatenate([P_j.flatten(), innov.ravel(), dy]),
                sS[j],
            ).reshape(m, m)
            S_j = 0.5 * (S_j + S_j.T) + 1e-6 * np.eye(m)  # 对称化+正则，保证可逆

            try:
                S_inv = np.linalg.inv(S_j)
                det_S = abs(np.linalg.det(S_j))
            except np.linalg.LinAlgError:
                S_inv, det_S = np.eye(m), 1.0
            det_S = max(det_S, eps)

            KG = P_j @ C_list[j].T @ S_inv
            X_m[j][:, k:k + 1] = A_list[j] @ X0[j] + KG @ innov

            expo = float(-0.5 * innov.T @ S_inv @ innov)
            a[j] = (
                eps if expo < -700
                else math.exp(expo) / (math.pow(2 * math.pi, m / 2) * math.sqrt(det_S))
            )
        a = np.clip(a, eps, None)

        # ---- 5) 模型后验概率更新 ----
        c = float(np.sum(a * c_bar))
        if c < eps:
            u = np.zeros(n)
            u[int(np.argmax(a))] = 1.0
        else:
            u = a * c_bar / c
            u = u / u.sum()

        # ---- 6) 全局融合 ----
        u_hist[:, k] = u
        X_out[:, k] = sum(X_m[j][:, k] * u[j] for j in range(n))
        X_pre = [X_m[j][:, k:k + 1].copy() for j in range(n)]

    return X_out, u_hist


# ================================================================
# 传统 IMM-KF 封装（直接复用仓库实现）
# ================================================================
def run_imm_kf(Y, x0, A_list, C_list, P_trans, Q_use, R_use):
    """运行传统 IMM-KF，返回融合状态估计 (ns, L)"""
    n = len(A_list)
    ns, L = x0.shape[0], Y.shape[1]
    p0 = np.eye(ns)
    Y3 = Y.reshape(Y.shape[0], L, 1)
    filters = [
        Kalmanfiltertrad(A_list[j], C_list[j], Q_use, R_use, Y3, x0[:, 0:1], p0)
        for j in range(n)
    ]
    imm = IMMKalman(P_trans, filters, np.ones(n) / n, x0[:, 0:1], p0, Y3)
    X_est = np.zeros((ns, L))
    X_est[:, 0:1] = x0[:, 0:1]
    for k in range(L):
        X_est[:, k:k + 1], _, _, _ = imm.predict()
    return X_est


# ================================================================
# 网络保存 / 加载
# ================================================================
def net_dims(n_models=2, ns=N_STATE, m=N_OBS):
    """各网络的输入/输出维度"""
    return dict(
        Q=(ns, ns * ns),
        P=(ns + ns * ns, ns * ns),
        S=(ns * ns + 2 * m, m * m),
        mu=(n_models, n_models * n_models),
    )


def save_nets(path, nets, scales):
    os.makedirs(path, exist_ok=True)
    torch.save(nets["Q"], os.path.join(path, "Qnet.pkl"))
    torch.save(nets["mu"], os.path.join(path, "munet.pkl"))
    for j, mdl in enumerate(nets["P"]):
        torch.save(mdl, os.path.join(path, f"Pnet{j + 1}.pkl"))
    for j, mdl in enumerate(nets["S"]):
        torch.save(mdl, os.path.join(path, f"Snet{j + 1}.pkl"))
    np.savez(
        os.path.join(path, "scales.npz"),
        Q=scales["Q"], mu=scales["mu"],
        P=np.array(scales["P"]), S=np.array(scales["S"]),
    )


def load_nets(path, n_models=2):
    def ld(name):
        mdl = torch.load(os.path.join(path, name), map_location="cpu", weights_only=False)
        mdl.eval()
        return mdl

    z = np.load(os.path.join(path, "scales.npz"))
    nets = dict(
        Q=ld("Qnet.pkl"),
        mu=ld("munet.pkl"),
        P=[ld(f"Pnet{j + 1}.pkl") for j in range(n_models)],
        S=[ld(f"Snet{j + 1}.pkl") for j in range(n_models)],
    )
    scales = dict(
        Q=float(z["Q"]), mu=float(z["mu"]),
        P=[float(v) for v in z["P"]], S=[float(v) for v in z["S"]],
    )
    return nets, scales
