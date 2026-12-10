# -*- coding: utf-8 -*-
"""
IMM-KalmanNet 平面位姿估计验证 —— 网络直接由 MuJoCo 仿真数据训练

与 run_mujoco_val.py 的平面阶段（网络由合成线性模型数据训练）不同,
本脚本的 Q/P/S/mu 四类网络全部使用 MuJoCo 双轮足机器人仿真轨迹训练:
  - 过程噪声标签 = 真实轨迹相对标称线性模型的残差协方差（即真实模型失配）
  - P/S 标签     = 在真实模态段上跑标准 KF 的预测/新息协方差
  - mu 标签      = 在真实轨迹上跑传统 IMM-KF 得到的预归一化混合概率
训练集 30 条 / 测试集 3 条互不重叠。

关键设计（保证模型可分辨性, 使模型概率具备物理意义）:
  估计层 10Hz（对应 LiDAR/视觉定位实际频率）+ 转弯角速度 ±2.0 rad/s
  → 单步转角 11.5°, 单步横向差异约 7mm, 与 2cm 观测噪声同量级

模型组 (n=4): 匀速直行 CV / 左转 CT(+2.0) / 右转 CT(-2.0) / 静止阻尼
状态 [x, vx, y, vy], 观测 [x, y]

用法:
    cd code/ch4_pose_estimation/imm_kalmannet
    ../../.venv/bin/python run_mj_planar_trained.py            # 无权重则先训练
    ../../.venv/bin/python run_mj_planar_trained.py --retrain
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
NET_DIR = os.path.join(HERE, "model_mj_planar_trained")
os.makedirs(OUT_DIR, exist_ok=True)

DT_SIM = 0.002        # MuJoCo 仿真步长
DT = 0.1              # 估计层周期 10Hz
OMEGA_NOM = 2.0       # CT 模型标称转弯角速度 rad/s
SIGMA_OBS = 0.02      # 观测噪声标准差 2cm
N_MC = 10             # 测试蒙特卡洛噪声实现次数
N_STATE, N_OBS, N_MODEL = 4, 2, 4

# seg(机动模式) → 模型索引: 1 直行→CV, 2 左转→CT+, 3 右转→CT-, 0 静止→阻尼
SEG2MODEL = {1: 0, 2: 1, 3: 2, 0: 3}
MODEL_NAMES = ["匀速直行 CV", "左转 CT+", "右转 CT−", "静止阻尼"]
MODEL_COLORS = ["b", "tab:green", "tab:purple", "tab:orange"]


# ================================================================
# 模型组
# ================================================================
def build_models(omega=OMEGA_NOM, dt=DT):
    A_cv = np.eye(4)
    A_cv[0, 1] = dt
    A_cv[2, 3] = dt

    def A_ct(w):
        s, c = math.sin(w * dt), math.cos(w * dt)
        return np.array([
            [1.0, s / w,         0.0, -(1.0 - c) / w],
            [0.0, c,             0.0, -s            ],
            [0.0, (1.0 - c) / w, 1.0, s / w         ],
            [0.0, s,             0.0, c             ],
        ])

    A_dp = A_cv.copy()
    A_dp[1, 1] = 0.2
    A_dp[3, 3] = 0.2

    C = np.array([[1., 0., 0., 0.],
                  [0., 0., 1., 0.]])
    A_list = [A_cv, A_ct(omega), A_ct(-omega), A_dp]
    n = len(A_list)
    P_true = np.full((n, n), 0.02)
    np.fill_diagonal(P_true, 1.0 - 0.02 * (n - 1))
    return A_list, [C] * n, P_true


# ================================================================
# MuJoCo 数据载入
# ================================================================
def load_set(fname):
    """载入轨迹集并降采样至估计频率, 返回 [(X_true, seg), ...]"""
    d = np.load(os.path.join(MJ_DIR, fname))
    step = int(round(DT / DT_SIM))
    out = []
    for i in range(d["base_x"].shape[0]):
        x = d["base_x"][i, ::step].astype(float)
        y = d["base_y"][i, ::step].astype(float)
        seg = d["seg"][i, ::step].astype(int)
        X = np.vstack([x, np.gradient(x, DT), y, np.gradient(y, DT)])
        out.append((X, seg))
    return out


# ================================================================
# 由 MuJoCo 数据构建训练集
# ================================================================
def resid_cov(X, seg, A_list):
    """真实轨迹相对标称模型的一步残差协方差（= 真实模型失配强度）"""
    res = []
    for k in range(1, X.shape[1]):
        A = A_list[SEG2MODEL[int(seg[k - 1])]]
        res.append(X[:, k] - A @ X[:, k - 1])
    R = np.array(res).T
    Q = np.cov(R)
    return Q + 1e-12 * np.eye(X.shape[0])   # 防奇异


def mode_runs(seg, model_idx, min_len=12):
    """提取属于指定模型的连续模态段 [(lo, hi), ...]"""
    tgt = [s for s, mi in SEG2MODEL.items() if mi == model_idx]
    mask = np.isin(seg, tgt)
    runs, lo = [], None
    for k, v in enumerate(mask):
        if v and lo is None:
            lo = k
        elif not v and lo is not None:
            if k - lo >= min_len:
                runs.append((lo, k))
            lo = None
    if lo is not None and len(mask) - lo >= min_len:
        runs.append((lo, len(mask)))
    return runs


def kf_labels(X, A, C, Q, R):
    """在给定真值段上跑标准 KF, 采集预测协方差 P 与新息协方差 S"""
    ns, L = X.shape
    m = C.shape[0]
    P_set = np.zeros((ns * ns, L))
    S_set = np.zeros((m * m, L))
    P_k = np.eye(ns) * 0.01
    for k in range(1, L):
        P_pre = A @ P_k @ A.T + Q
        S_k = C @ P_pre @ C.T + R
        H_k = P_pre @ C.T @ np.linalg.inv(S_k)
        P_k = (np.eye(ns) - H_k @ C) @ P_pre
        P_set[:, k] = P_pre.flatten()
        S_set[:, k] = S_k.flatten()
    return P_set, S_set


def build_training_data(train, A_list, C_list, P_true, rng):
    """由 MuJoCo 训练集构建 Q / P×n / S×n / mu 四类训练数据"""
    C = C_list[0]
    ns, m, n = N_STATE, N_OBS, len(A_list)
    R_obs = np.eye(m) * SIGMA_OBS ** 2

    fQ, tQ = [], []
    P_data = [([], []) for _ in range(n)]
    S_data = [([], []) for _ in range(n)]
    fmu, tmu = [], []

    for X, seg in train:
        L = X.shape[1]
        Y = X[[0, 2], :] + rng.normal(0, SIGMA_OBS, size=(m, L))
        Q_emp = resid_cov(X, seg, A_list)
        qf = Q_emp.flatten()

        # --- Q 网络: 输入=相对标称模型的状态残差, 标签=经验残差协方差 ---
        for k in range(2, L):
            A = A_list[SEG2MODEL[int(seg[k - 2])]]
            fQ.append(X[:, k - 1] - A @ X[:, k - 2])
            tQ.append(qf)

        # --- P/S 网络: 在真实模态段上取标签 ---
        for j in range(n):
            for lo, hi in mode_runs(seg, j):
                Xs, Ys = X[:, lo:hi], Y[:, lo:hi]
                P_set, S_set = kf_labels(Xs, A_list[j], C, Q_emp, R_obs)
                for k in range(2, Xs.shape[1]):
                    P_data[j][0].append(
                        np.concatenate([Xs[:, k - 1] - Xs[:, k - 2], qf]))
                    P_data[j][1].append(P_set[:, k])
                    innov = Ys[:, k] - C @ A_list[j] @ Xs[:, k - 1]
                    S_data[j][0].append(np.concatenate(
                        [P_set[:, k], innov, Ys[:, k] - Ys[:, k - 1]]))
                    S_data[j][1].append(S_set[:, k])

        # --- mu 网络: 传统 IMM-KF 的预归一化混合概率作为标签 ---
        Y3 = Y.reshape(m, L, 1)
        filters = [Kalmanfiltertrad(A_list[j], C, Q_emp, R_obs, Y3,
                                    X[:, 0:1], np.eye(ns)) for j in range(n)]
        imm = IMMKalman(P_true, filters, np.ones(n) / n, X[:, 0:1],
                        np.eye(ns), Y3)
        u_h = np.zeros((n, L))
        mu_h = np.zeros((n * n, L))
        u_h[:, 0] = np.ones(n) / n
        for k in range(1, L):
            _, u_k, mu1, _ = imm.predict()
            u_h[:, k] = np.asarray(u_k).ravel()
            mu_h[:, k] = mu1
        for k in range(1, L):
            fmu.append(u_h[:, k - 1])
            tmu.append(mu_h[:, k])

    pack = lambda a, b: (np.array(a), np.array(b))
    return (pack(fQ, tQ),
            [pack(*P_data[j]) for j in range(n)],
            [pack(*S_data[j]) for j in range(n)],
            pack(fmu, tmu))


def train_nets(train, A_list, C_list, P_true, epochs=3000):
    rng = np.random.default_rng(0)
    ns, m, n = N_STATE, N_OBS, len(A_list)
    print("    由 MuJoCo 训练集构建标签 ...")
    (fQ, tQ), P_sets, S_sets, (fmu, tmu) = build_training_data(
        train, A_list, C_list, P_true, rng)
    print(f"    样本量: Q {len(fQ)}, "
          f"P/S {[len(p[0]) for p in P_sets]}, mu {len(fmu)}")

    print("    训练网络 ...")
    t0 = time.time()
    netQ, sQ = cc.fit_net(GRUModelQ(ns, 1, ns * ns), fQ, tQ,
                          epochs=epochs, tag="Q ")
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
    netmu, smu = cc.fit_net(Modelmu(n, n * n), fmu, tmu,
                            epochs=epochs, tag="mu")
    print(f"    训练完成, 耗时 {time.time() - t0:.0f}s")

    nets = dict(Q=netQ, P=netP, S=netS, mu=netmu)
    scales = dict(Q=sQ, P=sP, S=sS, mu=smu)
    cc.save_nets(NET_DIR, nets, scales)
    return nets, scales


# ================================================================
# 测试
# ================================================================
def run_methods(X, A_list, C_list, P_true, nets, scales, rng, Q_nom):
    m, L = N_OBS, X.shape[1]
    Y = X[[0, 2], :] + rng.normal(0, SIGMA_OBS, size=(m, L))
    x0 = X[:, 0:2]
    R_true = np.eye(m) * SIGMA_OBS ** 2

    X_kfr = cc.run_imm_kf(Y, x0, A_list, C_list, P_true, Q_nom, R_true)

    # IMM-KFW: 先验未知——转移矩阵随机 + 噪声量级失配 ±1 个数量级。
    # 幅度经扫描校定: 仅“Q 偏小 + R 偏大”且各自偏离达两个数量级以上时
    # 滤波器会过度信任错误模型而忽略观测, 导致发散(非“参数不准”);
    # 此处限在 ±1 数量级以呈现明显劣化而不发散。保留 Q 各向异性结构,
    # 只失配量级。
    P_rand = rng.dirichlet([1.0] * len(A_list), size=len(A_list))
    Q_wr = Q_nom * 10 ** rng.uniform(-1.0, 1.0)
    R_wr = R_true * 10 ** rng.uniform(-1.0, 1.0)
    X_kfw = cc.run_imm_kf(Y, x0, A_list, C_list, P_rand, Q_wr, R_wr)

    X_kn, u_hist = cc.imm_kn_filter(Y, x0, A_list, C_list, nets, scales)
    return Y, X_kfr, X_kfw, X_kn, u_hist


def rmse(X, est):
    return float(np.sqrt(np.mean((X[0] - est[0]) ** 2 + (X[2] - est[2]) ** 2)))


def evaluate(test, A_list, C_list, P_true, nets, scales, Q_nom):
    keys = ("Origin", "IMM-KFR", "IMM-KFW", "IMM-KN")
    stats = {k: [] for k in keys}
    shows = []
    for ti, (X, seg) in enumerate(test):
        for i in range(N_MC):
            rng = np.random.default_rng(5000 + 100 * ti + i)
            Y, kfr, kfw, kn, u = run_methods(
                X, A_list, C_list, P_true, nets, scales, rng, Q_nom)
            stats["Origin"].append(float(np.sqrt(np.mean(
                (X[0] - Y[0]) ** 2 + (X[2] - Y[1]) ** 2))))
            stats["IMM-KFR"].append(rmse(X, kfr))
            stats["IMM-KFW"].append(rmse(X, kfw))
            stats["IMM-KN"].append(rmse(X, kn))
            if i == 0:
                shows.append(dict(X=X, seg=seg, Y=Y, kfr=kfr, kfw=kfw,
                                  kn=kn, u=u))
    print(f"\n    ===== 测试集 {len(test)} 条 × {N_MC} 次噪声实现: "
          f"位置 RMSE (cm) =====")
    print(f"    {'方法':<10}{'均值':>8}{'标准差':>8}")
    for k in keys:
        v = np.array(stats[k]) * 100
        print(f"    {k:<10}{v.mean():>8.2f}{v.std():>8.2f}")
    imp = (1 - np.mean(stats["IMM-KN"]) / np.mean(stats["IMM-KFW"])) * 100
    print(f"    IMM-KN 相对 IMM-KFW 降低 {imp:.1f}%")
    return stats, shows


def mode_accuracy(shows):
    """模型概率的模态识别准确率: argmax(u) 与真实模态的一致率"""
    tot = hit = 0
    for s in shows:
        truth = np.array([SEG2MODEL[int(v)] for v in s["seg"]])
        pred = np.argmax(s["u"], axis=0)
        sl = slice(2, len(truth))       # 跳过前两步初始化
        tot += (sl.stop - sl.start)
        hit += int(np.sum(pred[sl] == truth[sl]))
    acc = hit / max(tot, 1) * 100
    print(f"    模态识别准确率 (argmax μ vs 真实机动): {acc:.1f}%")
    return acc


ROLL_WIN = 10  # 1s 滑动窗口 @10Hz


def rolling(e2, win=ROLL_WIN):
    pad = win // 2
    ep = np.pad(e2, pad, mode="edge")
    k = np.ones(win) / win
    return np.sqrt(np.convolve(ep, k, mode="same")[pad:pad + len(e2)])


def make_figure(show, acc):
    X, seg, Y = show["X"], show["seg"], show["Y"]
    t = np.arange(X.shape[1]) * DT
    e2 = lambda est: (X[0] - est[0]) ** 2 + (X[2] - est[2]) ** 2
    e2_obs = (X[0] - Y[0]) ** 2 + (X[2] - Y[1]) ** 2

    fig = plt.figure(figsize=(11.2, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.3],
                          height_ratios=[1.0, 0.85])

    axt = fig.add_subplot(gs[:, 0])
    axt.plot(Y[0], Y[1], ".", color="0.75", ms=2.4, label="含噪观测")
    axt.plot(X[0], X[2], color="g", lw=2.0, label="真值轨迹")
    axt.plot(show["kfw"][0], show["kfw"][2], color="r", lw=1.0, label="IMM-KFW")
    axt.plot(show["kn"][0], show["kn"][2], color="b", lw=1.3,
             label="IMM-KalmanNet")
    axt.set_xlabel("x / m")
    axt.set_ylabel("y / m")
    axt.set_title("（a）平面二维轨迹估计")
    axt.axis("equal")
    axt.grid(True, ls=":", alpha=0.6)
    axt.legend(fontsize=8.5, framealpha=0.9, loc="upper left")

    # 局部特写: 定位 IMM-KFW 偏差峰值, 仅绘制该时段的轨迹片段,
    # 避免全程轨迹多次穿越窗口造成的视觉干扰
    err_kfw = np.hypot(X[0] - show["kfw"][0], X[2] - show["kfw"][2])
    k_star = int(np.argmax(err_kfw))
    w_seg = 15                                        # 特写时段 ±15 步
    lo = max(0, k_star - w_seg)
    hi = min(X.shape[1], k_star + w_seg)
    cx, cy = X[0, k_star], X[2, k_star]
    half = float(np.clip(1.6 * err_kfw[k_star], 0.06, 0.25))

    axins = axt.inset_axes([0.60, 0.04, 0.36, 0.36])
    axins.plot(Y[0, lo:hi], Y[1, lo:hi], ".", color="0.72", ms=4.0, alpha=0.9)
    axins.plot(X[0, lo:hi], X[2, lo:hi], color="g", lw=2.2)
    axins.plot(show["kfw"][0, lo:hi], show["kfw"][2, lo:hi], color="r", lw=1.3)
    axins.plot(show["kn"][0, lo:hi], show["kn"][2, lo:hi], color="b", lw=1.5)
    axins.set_xlim(cx - half, cx + half)
    axins.set_ylim(cy - half, cy + half)
    axins.set_aspect("equal")
    axins.tick_params(labelsize=7)
    axins.grid(True, ls=":", alpha=0.5)
    axins.set_title(f"局部特写（t = {k_star * DT:.1f} s）", fontsize=8.5, pad=3)
    for sp in axins.spines.values():
        sp.set_color("0.3")
    axt.indicate_inset_zoom(axins, edgecolor="0.25", lw=1.2, alpha=0.9)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, rolling(e2_obs) * 100, color="0.55", lw=1.2, label="Origin")
    ax1.plot(t, rolling(e2(show["kfr"])) * 100, color="tab:orange", ls="--",
             lw=1.2, label="IMM-KFR")
    ax1.plot(t, rolling(e2(show["kfw"])) * 100, color="r", lw=1.2,
             label="IMM-KFW")
    ax1.plot(t, rolling(e2(show["kn"])) * 100, color="b", lw=1.35,
             label="IMM-KalmanNet")
    ax1.set_ylabel("位置误差 / cm")
    ax1.set_xlim(t[0], t[-1])
    ax1.set_title("（b）1s 滑动窗口位置误差")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=8, framealpha=0.9, ncols=2)

    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    # 真实模态用背景色带标出
    truth = np.array([SEG2MODEL[int(v)] for v in seg])
    k0 = 0
    for k in range(1, len(truth) + 1):
        if k == len(truth) or truth[k] != truth[k0]:
            ax2.axvspan(t[k0], t[min(k, len(t) - 1)],
                        color=MODEL_COLORS[truth[k0]], alpha=0.13, lw=0)
            k0 = k
    for j, (nm, col) in enumerate(zip(MODEL_NAMES, MODEL_COLORS)):
        ax2.plot(t, show["u"][j], color=col, lw=1.3, label=nm)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("模型后验概率 $\\mu_j$")
    ax2.set_ylim(-0.04, 1.10)
    ax2.set_title(f"（c）模型概率与真实机动模态（背景色）— 识别准确率 {acc:.0f}%")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=8, framealpha=0.9, ncols=4)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_mj_planar_trained.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_mj_planar_trained.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    print("===== IMM-KalmanNet 平面验证（网络由 MuJoCo 仿真数据训练）=====")
    A_list, C_list, P_true = build_models()
    train = load_set("planar_train.npz")
    test = load_set("planar_test.npz")
    print(f"训练集 {len(train)} 条 / 测试集 {len(test)} 条, "
          f"每条 {train[0][0].shape[1]} 步 @ {1 / DT:.0f}Hz")

    if args.retrain or not os.path.exists(os.path.join(NET_DIR, "scales.npz")):
        nets, scales = train_nets(train, A_list, C_list, P_true)
    else:
        print("    [跳过训练] 加载 model_mj_planar_trained/")
        nets, scales = cc.load_nets(NET_DIR, len(A_list))

    # IMM-KFR 用训练集经验失配协方差的中位数作为"精确"标称 Q
    Q_nom = np.median(
        [resid_cov(X, seg, A_list) for X, seg in train], axis=0)

    stats, shows = evaluate(test, A_list, C_list, P_true, nets, scales, Q_nom)
    acc = mode_accuracy(shows)
    # 取跨度最大的测试轨迹作图
    idx = int(np.argmax([np.hypot(np.ptp(s["X"][0]), np.ptp(s["X"][2]))
                         for s in shows]))
    make_figure(shows[idx], acc)
    print("\n完成, 图件位于 results/ 目录。")


if __name__ == "__main__":
    main()
