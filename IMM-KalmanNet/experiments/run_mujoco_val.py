# -*- coding: utf-8 -*-
"""
基于 Slash 双轮足机器人 MuJoCo 仿真的 IMM-KalmanNet 验证

数据来源: slash_robot_control 仿真平台（500Hz 真值遥测, 见 data/mujoco/*.npz）
- exp_planar_2d : 静止→直行→左转→右转→停车  (平面二维机动)
- exp_sideslope : 静止→加速→爬坡巡航→急停  (平面多模态, 15.5s)

验证内容(平面 x-y): 状态 [x,vx,y,vy], 观测 [x,y],
模型 {匀速 CV, 左转 CT+, 右转 CT-, 阻尼(准静止)}, n=4

方法论与论文 RML 实验一致: 网络用对应线性模型的合成数据训练,
在 MuJoCo 真值轨迹 + 注入观测噪声上测试, 对比 Origin/IMM-KFR/IMM-KFW/IMM-KN。

用法:
    cd code/ch4_pose_estimation/imm_kalmannet
    ../../.venv/bin/python run_mujoco_val.py            # 无权重则先训练
    ../../.venv/bin/python run_mujoco_val.py --retrain  # 强制重训
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

torch.Tensor.cuda = lambda self, *a, **kw: self
nn.Module.cuda = lambda self, *a, **kw: self

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from function import (GRUModelQ, GRUModelP, GRUModelS, Modelmu,
                      Kalmanfiltertrad, IMMKalman)
import cvct_core as cc

plt.rcParams["font.sans-serif"] = [
    "Songti SC", "STSong", "PingFang SC", "Heiti TC", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

HERE = os.path.dirname(os.path.abspath(__file__))
MJ_DIR = os.path.join(HERE, "data", "mujoco")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

DT = 0.02          # 500Hz 真值降采样至 50Hz
SIGMA_OBS = 0.02   # 测试注入的观测噪声标准差 2cm (UWB/视觉定位量级)
N_MC = 10          # 蒙特卡洛噪声实现次数

np.random.seed(0)
torch.manual_seed(0)


# ================================================================
# 运动模型定义
# ================================================================
def planar_models(omega=0.5):
    """平面: 状态 [x, vx, y, vy], 观测 [x, y]

    四模型对应机器人实际机动模式: 匀速直行 / 左转 / 右转 / 静止(阻尼)
    CT 转弯角速度 ±omega 与仿真指令一致
    """
    A_cv = np.eye(4)
    A_cv[0, 1] = DT
    A_cv[2, 3] = DT

    def A_ct(w):
        s, c = math.sin(w * DT), math.cos(w * DT)
        return np.array([
            [1.0, s / w,           0.0, -(1.0 - c) / w],
            [0.0, c,               0.0, -s            ],
            [0.0, (1.0 - c) / w,   1.0, s / w         ],
            [0.0, s,               0.0, c             ],
        ])

    A_dp = A_cv.copy()          # 阻尼模型: 速度快速衰减(静止/制动)
    rho = 0.3
    A_dp[1, 1] = rho
    A_dp[3, 3] = rho

    C = np.array([[1., 0., 0., 0.],
                  [0., 0., 1., 0.]])
    A_list = [A_cv, A_ct(omega), A_ct(-omega), A_dp]
    n = len(A_list)
    P_true = np.full((n, n), 0.01)
    np.fill_diagonal(P_true, 1.0 - 0.01 * (n - 1))
    return A_list, [C] * n, P_true


# ================================================================
# 合成训练数据(机器人尺度)
# ================================================================
Q_RNG = (-7.0, -3.5)     # log10 过程噪声方差
R_RNG = (-4.6, -2.6)     # log10 观测噪声方差 (σ≈0.5~5cm)


def _init_state(ns, rng):
    """训练轨迹初始状态: 位置 ±5m, 速度 ±1.2m/s"""
    x0 = np.zeros((ns, 1))
    for i in range(0, ns, 2):
        x0[i, 0] = rng.uniform(-5.0, 5.0)
        x0[i + 1, 0] = rng.uniform(-1.2, 1.2)
    return x0


def gen_switch_traj(A_list, C, ns, m, L, rng, p_switch):
    """模态切换轨迹(训练 Q/mu 网络)"""
    q = 10 ** rng.uniform(*Q_RNG)
    r = 10 ** rng.uniform(*R_RNG)
    Qm = np.eye(ns) * q
    Rm = np.eye(m) * r
    wk = rng.multivariate_normal(np.zeros(ns), Qm, size=L).T
    vk = rng.multivariate_normal(np.zeros(m), Rm, size=L).T
    X = np.zeros((ns, L))
    Y = np.zeros((m, L))
    mode = np.zeros(L, dtype=int)
    X[:, 0:1] = _init_state(ns, rng)
    Y[:, 0:1] = C @ X[:, 0:1] + vk[:, 0:1]
    cur = int(rng.integers(len(A_list)))
    for k in range(1, L):
        if rng.random() < p_switch:
            cur = int(rng.integers(len(A_list)))
        mode[k] = cur
        X[:, k:k + 1] = A_list[cur] @ X[:, k - 1:k] + wk[:, k:k + 1]
        Y[:, k:k + 1] = C @ X[:, k:k + 1] + vk[:, k:k + 1]
    return X, Y, mode, np.cov(wk), q, r


def gen_pure_traj_kf(A, C, ns, m, L, rng):
    """单一模型轨迹 + 标准 KF 标签(训练 P/S 网络)"""
    q = 10 ** rng.uniform(*Q_RNG)
    r = 10 ** rng.uniform(*R_RNG)
    Qm = np.eye(ns) * q
    Rm = np.eye(m) * r
    wk = rng.multivariate_normal(np.zeros(ns), Qm, size=L).T
    vk = rng.multivariate_normal(np.zeros(m), Rm, size=L).T
    X = np.zeros((ns, L))
    Y = np.zeros((m, L))
    X[:, 0:1] = _init_state(ns, rng)
    Y[:, 0:1] = C @ X[:, 0:1] + vk[:, 0:1]
    for k in range(1, L):
        X[:, k:k + 1] = A @ X[:, k - 1:k] + wk[:, k:k + 1]
        Y[:, k:k + 1] = C @ X[:, k:k + 1] + vk[:, k:k + 1]

    P_set = np.zeros((ns * ns, L))
    S_set = np.zeros((m * m, L))
    P_k = np.eye(ns)
    x_k = X[:, 0:1].copy()
    for k in range(1, L):
        P_pre = A @ P_k @ A.T + Qm
        S_k = C @ P_pre @ C.T + Rm
        H_k = P_pre @ C.T @ np.linalg.inv(S_k)
        x_k = A @ x_k + H_k @ (Y[:, k:k + 1] - C @ A @ x_k)
        P_k = (np.eye(ns) - H_k @ C) @ P_pre
        P_set[:, k] = P_pre.flatten()
        S_set[:, k] = S_k.flatten()
    return X, Y, P_set, S_set, np.cov(wk)


def build_datasets(A_list, C, ns, m, P_true, rng,
                   num_sw=80, num_pure=80, L=200, p_switch=0.03):
    """构建 Q/P/S/mu 四类训练集(特征/标签定义与仓库一致)"""
    sw = [gen_switch_traj(A_list, C, ns, m, L, rng, p_switch)
          for _ in range(num_sw)]
    pure = [[gen_pure_traj_kf(A, C, ns, m, L, rng) for _ in range(num_pure)]
            for A in A_list]

    fQ, tQ = [], []
    for X, _, mode, Qc, _, _ in sw:
        for k in range(2, X.shape[1]):
            fQ.append(X[:, k - 1] - A_list[mode[k - 2]] @ X[:, k - 2])
            tQ.append(Qc.flatten())

    P_sets, S_sets = [], []
    for j, A in enumerate(A_list):
        fP, tP, fS, tS = [], [], [], []
        for X, Y, P_set, S_set, Qc in pure[j]:
            qf = Qc.flatten()
            for k in range(2, X.shape[1]):
                fP.append(np.concatenate([X[:, k - 1] - X[:, k - 2], qf]))
                tP.append(P_set[:, k])
                innov = Y[:, k] - C @ A @ X[:, k - 1]
                fS.append(np.concatenate([P_set[:, k], innov, Y[:, k] - Y[:, k - 1]]))
                tS.append(S_set[:, k])
        P_sets.append((np.array(fP), np.array(tP)))
        S_sets.append((np.array(fS), np.array(tS)))

    fmu, tmu = [], []
    n = len(A_list)
    for X, Y, _, _, q, r in sw:
        L_i = X.shape[1]
        Qm = np.eye(ns) * q
        Rm = np.eye(m) * r
        Y3 = Y.reshape(m, L_i, 1)
        filters = [Kalmanfiltertrad(A_list[j], C, Qm, Rm, Y3, X[:, 0:1], np.eye(ns))
                   for j in range(n)]
        imm = IMMKalman(P_true, filters, np.ones(n) / n, X[:, 0:1], np.eye(ns), Y3)
        u_hist = np.zeros((n, L_i))
        mu_hist = np.zeros((n * n, L_i))
        u_hist[:, 0] = np.ones(n) / n
        for k in range(1, L_i):
            _, u_k, mu1, _ = imm.predict()
            u_hist[:, k] = np.asarray(u_k).ravel()
            mu_hist[:, k] = mu1
        for k in range(1, L_i):
            fmu.append(u_hist[:, k - 1])
            tmu.append(mu_hist[:, k])

    return (np.array(fQ), np.array(tQ)), P_sets, S_sets, (np.array(fmu), np.array(tmu))


def train_phase(A_list, C_list, ns, m, P_true, net_dir, seed=0, epochs=2500):
    """训练全部网络并保存"""
    rng = np.random.default_rng(seed)
    C = C_list[0]
    n = len(A_list)
    print(f"    生成训练数据 (n={n}, ns={ns}) ...")
    (fQ, tQ), P_sets, S_sets, (fmu, tmu) = build_datasets(
        A_list, C, ns, m, P_true, rng)

    print("    训练网络 ...")
    t0 = time.time()
    netQ, sQ = cc.fit_net(GRUModelQ(ns, 1, ns * ns), fQ, tQ, epochs=epochs, tag="Q ")
    netP, sP, netS, sS = [], [], [], []
    for j in range(n):
        mdl, sc = cc.fit_net(GRUModelP(ns + ns * ns, 1, ns * ns),
                             *P_sets[j], epochs=epochs, tag=f"P{j + 1}")
        netP.append(mdl)
        sP.append(sc)
        mdl, sc = cc.fit_net(GRUModelS(ns * ns + 2 * m, 1, m * m),
                             *S_sets[j], epochs=epochs, tag=f"S{j + 1}")
        netS.append(mdl)
        sS.append(sc)
    netmu, smu = cc.fit_net(Modelmu(n, n * n), fmu, tmu, epochs=epochs, tag="mu")
    print(f"    训练完成, 耗时 {time.time() - t0:.0f}s")

    nets = dict(Q=netQ, P=netP, S=netS, mu=netmu)
    scales = dict(Q=sQ, P=sP, S=sS, mu=smu)
    cc.save_nets(net_dir, nets, scales)
    return nets, scales


# ================================================================
# MuJoCo 数据载入与测试
# ================================================================
def load_mj(name, comps):
    """载入 MuJoCo 遥测并降采样, comps 为位置通道名列表"""
    d = np.load(os.path.join(MJ_DIR, f"{name}.npz"))
    step = int(round(DT / float(d["t"][1] - d["t"][0])))
    t = np.asarray(d["t"][::step], dtype=float)
    pos = [np.asarray(d[c][::step], dtype=float) for c in comps]
    vel = [np.gradient(p, DT) for p in pos]
    extra = {}
    for key in ("vel_sp", "seg", "yaw", "yaw_rate"):
        if key in d:
            extra[key] = np.asarray(d[key][::step], dtype=float)
    return t, pos, vel, extra


def make_truth(pos, vel):
    """组装真值状态矩阵 [p1,v1,p2,v2]"""
    rows = []
    for p, v in zip(pos, vel):
        rows.extend([p, v])
    return np.vstack(rows)


def run_methods(X_full, A_list, C_list, P_true, nets, scales, rng,
                q_nom=1e-5, obs_idx=(0, 2)):
    """注入观测噪声并运行四方法, 返回观测与三种估计"""
    ns = X_full.shape[0]
    L = X_full.shape[1]
    m = len(obs_idx)
    Y = X_full[list(obs_idx), :] + rng.normal(0, SIGMA_OBS, size=(m, L))
    x0 = X_full[:, 0:2]

    R_true = np.eye(m) * SIGMA_OBS ** 2
    Q_nom = np.eye(ns) * q_nom
    X_kfr = cc.run_imm_kf(Y, x0, A_list, C_list, P_true, Q_nom, R_true)

    # IMM-KFW: 先验未知——转移矩阵随机 + 噪声量级失配 ±1 个数量级。
    # 过宽的失配（尤其 Q 偏小与 R 偏大叠加）会使滤波器忽略观测而发散,
    # 属于失效而非“参数不准”, 故限定在 ±1 数量级。
    P_rand = rng.dirichlet([1.0] * len(A_list), size=len(A_list))
    Q_wr = Q_nom * 10 ** rng.uniform(-1.0, 1.0)
    R_wr = R_true * 10 ** rng.uniform(-1.0, 1.0)
    X_kfw = cc.run_imm_kf(Y, x0, A_list, C_list, P_rand, Q_wr, R_wr)

    X_kn, u_hist = cc.imm_kn_filter(Y, x0, A_list, C_list, nets, scales)
    return Y, X_kfr, X_kfw, X_kn, u_hist


def pos_rmse(X_full, est, obs_idx=(0, 2)):
    i, j = obs_idx
    return float(np.sqrt(np.mean((X_full[i] - est[i]) ** 2
                                 + (X_full[j] - est[j]) ** 2)))


def pos_rmse_obs(X_full, Y, obs_idx=(0, 2)):
    i, j = obs_idx
    return float(np.sqrt(np.mean((X_full[i] - Y[0]) ** 2
                                 + (X_full[j] - Y[1]) ** 2)))


def evaluate(name, X_full, A_list, C_list, P_true, nets, scales, q_nom):
    """N_MC 次噪声实现的统计 + 返回首次实现用于绘图"""
    stats = {k: [] for k in ("Origin", "IMM-KFR", "IMM-KFW", "IMM-KN")}
    first = None
    for i in range(N_MC):
        rng = np.random.default_rng(3000 + i)
        Y, X_kfr, X_kfw, X_kn, u_hist = run_methods(
            X_full, A_list, C_list, P_true, nets, scales, rng, q_nom)
        stats["Origin"].append(pos_rmse_obs(X_full, Y))
        stats["IMM-KFR"].append(pos_rmse(X_full, X_kfr))
        stats["IMM-KFW"].append(pos_rmse(X_full, X_kfw))
        stats["IMM-KN"].append(pos_rmse(X_full, X_kn))
        if first is None:
            first = dict(Y=Y, kfr=X_kfr, kfw=X_kfw, kn=X_kn, u=u_hist)

    print(f"\n    ===== {name}: 位置 RMSE (cm, {N_MC} 次噪声实现) =====")
    print(f"    {'方法':<10}{'均值':>8}{'标准差':>8}")
    for k, v in stats.items():
        v = np.array(v) * 100
        print(f"    {k:<10}{v.mean():>8.2f}{v.std():>8.2f}")
    imp = (1 - np.mean(stats["IMM-KN"]) / np.mean(stats["IMM-KFW"])) * 100
    print(f"    IMM-KN 相对 IMM-KFW 降低 {imp:.1f}%")
    return stats, first


ROLL_WIN = 50  # 1s 滑动窗口


def rolling(err2, win=ROLL_WIN):
    pad = win // 2
    ep = np.pad(err2, pad, mode="edge")
    k = np.ones(win) / win
    return np.sqrt(np.convolve(ep, k, mode="same")[pad:pad + len(err2)])


# ================================================================
# 平面 x-y 验证 (MuJoCo 二维机动实验)
# ================================================================
def phase_planar(retrain):
    print("\n========== 平面 x-y (MuJoCo 二维机动轨迹) ==========")
    A_list, C_list, P_true = planar_models()
    net_dir = os.path.join(HERE, "model_mj_planar")
    if retrain or not os.path.exists(os.path.join(net_dir, "scales.npz")):
        nets, scales = train_phase(A_list, C_list, 4, 2, P_true, net_dir, seed=1)
    else:
        print("    [跳过训练] 加载 model_mj_planar/")
        nets, scales = cc.load_nets(net_dir, len(A_list))

    # 主实验: MuJoCo 二维机动轨迹（静止/直行/左转/右转/停车）
    t, pos, vel, extra = load_mj("exp_planar_2d", ["base_x", "base_y"])
    X_full = make_truth(pos, vel)
    stats, first = evaluate("planar_2d", X_full, A_list, C_list, P_true,
                            nets, scales, q_nom=1e-5)

    # 对照实验: sideslope（含坡道/单边高台扰动的纵向机动）
    t_s, pos_s, vel_s, _ = load_mj("exp_sideslope", ["base_x", "base_y"])
    Xs = make_truth(pos_s, vel_s)
    evaluate("sideslope", Xs, A_list, C_list, P_true, nets, scales, q_nom=1e-5)

    # ---- 图: (a) 二维轨迹对比 (b) 滑动窗口误差 (c) 模型后验概率 ----
    e2 = lambda est: (X_full[0] - est[0]) ** 2 + (X_full[2] - est[2]) ** 2
    e2_obs = (X_full[0] - first["Y"][0]) ** 2 + (X_full[2] - first["Y"][1]) ** 2

    fig = plt.figure(figsize=(11.2, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 0.8])

    # (a) 二维轨迹
    axt = fig.add_subplot(gs[:, 0])
    axt.plot(first["Y"][0], first["Y"][1], ".", color="0.75", ms=2.2, label="含噪观测")
    axt.plot(X_full[0], X_full[2], color="g", lw=2.0, label="真值轨迹")
    axt.plot(first["kfw"][0], first["kfw"][2], color="r", lw=1.0, label="IMM-KFW")
    axt.plot(first["kn"][0], first["kn"][2], color="b", lw=1.3, label="IMM-KalmanNet")
    axt.set_xlabel("x / m")
    axt.set_ylabel("y / m")
    axt.set_title("（a）平面二维轨迹估计")
    axt.axis("equal")
    axt.grid(True, ls=":", alpha=0.6)
    axt.legend(fontsize=8.5, framealpha=0.9, loc="upper left")

    # 局部特写: 定位 IMM-KFW 偏差峰值, 仅绘制该时段的轨迹片段,
    # 避免全程轨迹多次穿越窗口造成的视觉干扰
    err_kfw = np.hypot(X_full[0] - first["kfw"][0], X_full[2] - first["kfw"][2])
    k_star = int(np.argmax(err_kfw))
    w_seg = 25                                        # 特写时段 ±25 步
    lo = max(0, k_star - w_seg)
    hi = min(X_full.shape[1], k_star + w_seg)
    cx, cy = X_full[0, k_star], X_full[2, k_star]
    half = float(np.clip(1.6 * err_kfw[k_star], 0.06, 0.25))

    axins = axt.inset_axes([0.60, 0.04, 0.36, 0.36])
    axins.plot(first["Y"][0, lo:hi], first["Y"][1, lo:hi], ".",
               color="0.72", ms=4.0, alpha=0.9)
    axins.plot(X_full[0, lo:hi], X_full[2, lo:hi], color="g", lw=2.2)
    axins.plot(first["kfw"][0, lo:hi], first["kfw"][2, lo:hi], color="r", lw=1.3)
    axins.plot(first["kn"][0, lo:hi], first["kn"][2, lo:hi], color="b", lw=1.5)
    axins.set_xlim(cx - half, cx + half)
    axins.set_ylim(cy - half, cy + half)
    axins.set_aspect("equal")
    axins.tick_params(labelsize=7)
    axins.grid(True, ls=":", alpha=0.5)
    axins.set_title(f"局部特写（t = {t[k_star]:.1f} s）", fontsize=8.5, pad=3)
    for sp in axins.spines.values():
        sp.set_color("0.3")
    axt.indicate_inset_zoom(axins, edgecolor="0.25", lw=1.2, alpha=0.9)

    # (b) 滑动窗口误差
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, rolling(e2_obs) * 100, color="0.55", lw=1.2, label="Origin")
    ax1.plot(t, rolling(e2(first["kfr"])) * 100, color="tab:orange", ls="--",
             lw=1.2, label="IMM-KFR")
    ax1.plot(t, rolling(e2(first["kfw"])) * 100, color="r", lw=1.2, label="IMM-KFW")
    ax1.plot(t, rolling(e2(first["kn"])) * 100, color="b", lw=1.35,
             label="IMM-KalmanNet")
    ax1.set_ylabel("位置误差 / cm")
    ax1.set_xlim(t[0], t[-1])
    ax1.set_title("（b）1s 滑动窗口位置误差")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=8, framealpha=0.9, ncols=2)

    # (c) 模型后验概率 + 真实机动段分隔
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    names = ["匀速直行", "左转 CT+", "右转 CT-", "静止阻尼"]
    cols = ["b", "tab:green", "tab:purple", "tab:orange"]
    for j, (nm, col) in enumerate(zip(names, cols)):
        ax2.plot(t, first["u"][j], color=col, lw=1.2, label=nm)
    if "seg" in extra:                     # 机动段切换时刻竖线
        sg = extra["seg"]
        for k in np.where(np.diff(sg) != 0)[0]:
            ax2.axvline(t[k + 1], color="0.6", ls=":", lw=0.9)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("模型后验概率 $\\mu_j$")
    ax2.set_ylim(-0.04, 1.10)
    ax2.set_title("（c）IMM-KalmanNet 模型概率（竖线为真实机动切换）")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=8, framealpha=0.9, ncols=4)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_mj_planar.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_mj_planar.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    phase_planar(args.retrain)
    print("\nMuJoCo 验证完成, 图件位于 results/ 目录。")


if __name__ == "__main__":
    main()
