# -*- coding: utf-8 -*-
"""
[最小验证·评估] 真实 LiDAR-SLAM 定位观测 vs 论文合成噪声观测 —— 四方法对比

目的: 判断把观测源从"真值+2cm 白噪声"换成真实定位链路后,
     四方法 (Origin / IMM-KFR / IMM-KFW / IMM-KalmanNet) 的相对关系如何变化。

复用 run_mj_planar_trained.py 的全部口径 (模型组/DT/评价指标/失配方式),
网络直接加载 model_mj_planar_trained/ (以 2cm 合成噪声训练), 不重训 ——
这样能同时看出"观测域迁移"对已训网络的影响。

两种观测并列评估:
  synth : 真值 + N(0, 2cm²)      —— 论文原口径 (基准参照)
  real  : 真实定位输出 obs_x/obs_y —— 新链路
IMM-KFR 的 R 各自"尽力标定": synth 用真实 σ²I; real 用定位误差经验协方差
  (这是解析滤波器能做到的最好情况, 但仍无法表达时间相关性)

运行:
  cd code/ch4_pose_estimation/imm_kalmannet
  ../../.venv/bin/python eval_real_obs_check.py
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

torch.Tensor.cuda = lambda self, *a, **kw: self
nn.Module.cuda = lambda self, *a, **kw: self

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cvct_core as cc                                      # noqa: E402
from run_mj_planar_trained import (build_models, resid_cov,  # noqa: E402
                                   load_set, rmse, DT, SIGMA_OBS,
                                   SEG2MODEL, N_OBS, NET_DIR)

plt.rcParams["font.sans-serif"] = ["Songti SC", "STSong", "PingFang SC",
                                   "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

DATA = os.path.join(HERE, "data", "mujoco", "planar_real_obs_check.npz")
OUT_DIR = os.path.join(HERE, "results")
KEYS = ("Origin", "IMM-KFR", "IMM-KFW", "IMM-KN")


def load_real():
    """载入真实定位观测数据, 裁掉定位初始化前的 NaN 段"""
    z = np.load(DATA)
    obs = np.stack([z["obs_x"], z["obs_y"]], axis=1)     # (mc, 2, L)
    ok = np.all(np.isfinite(obs), axis=(0, 1))
    lo = int(np.argmax(ok))                              # 首个全 MC 有效帧
    runs = []
    for r in range(obs.shape[0]):
        tx, ty = z["truth_x"][r, lo:], z["truth_y"][r, lo:]
        X = np.vstack([tx, np.gradient(tx, DT), ty, np.gradient(ty, DT)])
        runs.append(dict(
            X=X, seg=z["seg10"][r, lo:].astype(int),
            Y_real=obs[r, :, lo:],
            odom=np.vstack([z["odom_x"][r, lo:], z["odom_y"][r, lo:]]),
            fit=z["fitness"][r, lo:],
        ))
    return runs, lo


def err_stats(name, e):
    """误差统计: 与滤波器假设的 iid 高斯做对照 (峰度≈3 / 自相关≈0 才成立)"""
    e = e[np.isfinite(e)]
    ac = lambda k: float(np.dot(e[:-k] - e.mean(), e[k:] - e.mean())
                         / np.dot(e - e.mean(), e - e.mean()))
    print(f"    {name:<22}RMS={np.sqrt((e ** 2).mean()) * 100:5.2f}cm  "
          f"std={e.std() * 100:5.2f}cm  峰度={((e - e.mean()) ** 4).mean() / e.var() ** 2:5.2f}  "
          f"AC(1)={ac(1):+.3f} AC(3)={ac(3):+.3f}")


def run_four(X, Y, R_kfr, A_list, C_list, P_true, nets, scales, Q_nom, rng):
    """四方法一次评估 (KFW 失配方式与 run_mj_planar_trained 完全一致)"""
    x0 = X[:, 0:2]
    kfr = cc.run_imm_kf(Y, x0, A_list, C_list, P_true, Q_nom, R_kfr)
    P_rand = rng.dirichlet([1.0] * len(A_list), size=len(A_list))
    Q_wr = Q_nom * 10 ** rng.uniform(-1.0, 1.0)
    R_wr = R_kfr * 10 ** rng.uniform(-1.0, 1.0)
    kfw = cc.run_imm_kf(Y, x0, A_list, C_list, P_rand, Q_wr, R_wr)
    kn, u = cc.imm_kn_filter(Y, x0, A_list, C_list, nets, scales)
    origin = float(np.sqrt(np.mean((X[0] - Y[0]) ** 2 + (X[2] - Y[1]) ** 2)))
    return dict(Origin=origin, **{"IMM-KFR": rmse(X, kfr), "IMM-KFW": rmse(X, kfw),
                                  "IMM-KN": rmse(X, kn)}), (kfr, kfw, kn, u)


def report(tag, stats):
    print(f"\n    ===== {tag} — 位置 RMSE (cm) =====")
    print(f"    {'方法':<12}{'均值':>8}{'标准差':>8}")
    for k in KEYS:
        v = np.array(stats[k]) * 100
        print(f"    {k:<12}{v.mean():>8.2f}{v.std():>8.2f}")
    imp = (1 - np.mean(stats["IMM-KN"]) / np.mean(stats["IMM-KFW"])) * 100
    print(f"    IMM-KN 相对 IMM-KFW: {imp:+.1f}%")
    r = np.mean(stats["IMM-KN"]) / np.mean(stats["IMM-KFR"])
    print(f"    IMM-KN / IMM-KFR   : {r:.3f}  ({'优于' if r < 1 else '劣于'}精确基线)")


def mode_acc(seg, u):
    truth = np.array([SEG2MODEL[int(v)] for v in seg])
    pred = np.argmax(u, axis=0)
    return float(np.mean(pred[2:] == truth[2:]) * 100)


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    print("===== 最小验证: 真实 LiDAR-SLAM 定位观测 vs 合成 2cm 噪声观测 =====")
    A_list, C_list, P_true = build_models()
    nets, scales = cc.load_nets(NET_DIR, len(A_list))
    print(f"网络: {os.path.basename(NET_DIR)} (以 2cm 合成噪声训练, 未重训)")

    # Q_nom 口径与论文一致: 训练集经验失配协方差中位数
    train = load_set("planar_train.npz")
    Q_nom = np.median([resid_cov(X, seg, A_list) for X, seg in train], axis=0)

    runs, lo = load_real()
    L = runs[0]["X"].shape[1]
    print(f"数据: {len(runs)} 次扫描相位实现 × {L} 步 @{1/DT:.0f}Hz "
          f"(裁掉定位初始化前 {lo} 帧)")

    # ---- 观测误差统计特性 ----
    print("\n[1] 观测误差统计特性 (滤波器假设 iid 高斯: 峰度≈3, AC≈0)")
    rng0 = np.random.default_rng(1234)
    e_syn = rng0.normal(0, SIGMA_OBS, size=2 * L)
    err_stats("合成 2cm 白噪声", e_syn)
    r0 = runs[0]
    err_stats("真实 SLAM 定位", np.hstack([r0["Y_real"][0] - r0["X"][0],
                                          r0["Y_real"][1] - r0["X"][2]]))
    err_stats("纯里程计 (对照)", np.hstack([r0["odom"][0] - r0["X"][0],
                                          r0["odom"][1] - r0["X"][2]]))
    print(f"    定位 fitness: {r0['fit'].min():.3f}~{r0['fit'].max():.3f} "
          f"(均 {r0['fit'].mean():.3f})")

    # ---- 四方法评估 ----
    print("\n[2] 四方法对比")
    stats_s = {k: [] for k in KEYS}
    stats_r = {k: [] for k in KEYS}
    shows = {}
    for ri, r in enumerate(runs):
        X, Y_real = r["X"], r["Y_real"]
        # synth: 论文原口径 (每次实现独立噪声), KFR 用真实 σ²I
        rng = np.random.default_rng(5000 + ri)
        Y_syn = X[[0, 2], :] + rng.normal(0, SIGMA_OBS, size=(N_OBS, X.shape[1]))
        s, out_s = run_four(X, Y_syn, np.eye(N_OBS) * SIGMA_OBS ** 2,
                            A_list, C_list, P_true, nets, scales, Q_nom,
                            np.random.default_rng(7000 + ri))
        for k in KEYS:
            stats_s[k].append(s[k])
        # real: KFR 的 R 用定位误差经验协方差 ("尽力标定"上界)
        e = Y_real - X[[0, 2], :]
        R_emp = np.cov(e) + 1e-12 * np.eye(N_OBS)
        s, out_r = run_four(X, Y_real, R_emp, A_list, C_list, P_true,
                            nets, scales, Q_nom, np.random.default_rng(7000 + ri))
        for k in KEYS:
            stats_r[k].append(s[k])
        if ri == 0:
            shows = dict(X=X, seg=r["seg"], Y_syn=Y_syn, Y_real=Y_real,
                         syn=out_s, real=out_r, R_emp=R_emp)

    report("观测 = 合成 2cm 白噪声 (论文原口径)", stats_s)
    report("观测 = 真实 LiDAR-SLAM 定位", stats_r)

    print("\n[3] 模态识别准确率 (argmax μ vs 真实机动)")
    print(f"    synth 观测: {mode_acc(shows['seg'], shows['syn'][3]):.1f}%")
    print(f"    real  观测: {mode_acc(shows['seg'], shows['real'][3]):.1f}%")
    print(f"\n    R 经验协方差 (real): diag = "
          f"{np.diag(shows['R_emp']) * 1e4} cm²")

    make_figure(shows, stats_s, stats_r)
    print("\n完成 -> results/fig_real_obs_check.png")


def make_figure(sh, stats_s, stats_r):
    X, seg = sh["X"], sh["seg"]
    t = np.arange(X.shape[1]) * DT
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))

    # (a) 轨迹: 真值 / 两种观测
    ax = axes[0, 0]
    ax.plot(X[0], X[2], "g-", lw=2, label="真值", zorder=3)
    ax.scatter(sh["Y_syn"][0], sh["Y_syn"][1], s=3, c="0.6",
               label="合成 2cm 观测", zorder=1)
    ax.scatter(sh["Y_real"][0], sh["Y_real"][1], s=3, c="tab:red",
               label="真实定位观测", zorder=2)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("(a) 平面轨迹与两种观测", fontsize=11)
    ax.axis("equal"); ax.grid(True, ls=":", alpha=0.6); ax.legend(fontsize=8)

    # (b) 观测误差时间序列 (体现真实定位的时间相关性)
    ax = axes[0, 1]
    e_syn = np.hypot(sh["Y_syn"][0] - X[0], sh["Y_syn"][1] - X[2]) * 100
    e_real = np.hypot(sh["Y_real"][0] - X[0], sh["Y_real"][1] - X[2]) * 100
    ax.plot(t, e_syn, color="0.6", lw=0.9, label=f"合成 (RMS {np.sqrt((e_syn**2).mean()):.2f}cm)")
    ax.plot(t, e_real, "tab:red", lw=1.2, label=f"真实定位 (RMS {np.sqrt((e_real**2).mean()):.2f}cm)")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("观测误差 (cm)")
    ax.set_title("(b) 观测误差时间序列", fontsize=11)
    ax.grid(True, ls=":", alpha=0.6); ax.legend(fontsize=8)

    # (c)(d) 两种观测下的滤波误差
    for col, (Y, out, tag) in enumerate([
            (sh["Y_syn"], sh["syn"], "合成 2cm 观测"),
            (sh["Y_real"], sh["real"], "真实定位观测")]):
        ax = axes[1, col]
        eo = np.hypot(Y[0] - X[0], Y[1] - X[2]) * 100
        ax.plot(t, eo, color="0.7", lw=0.8, label="Origin")
        for est, c, lb, ls in [(out[0], "tab:orange", "IMM-KFR", "--"),
                               (out[1], "tab:red", "IMM-KFW", "-"),
                               (out[2], "tab:blue", "IMM-KalmanNet", "-")]:
            ax.plot(t, np.hypot(X[0] - est[0], X[2] - est[2]) * 100,
                    color=c, ls=ls, lw=1.3, label=lb)
        ax.set_xlabel("时间 (s)"); ax.set_ylabel("位置误差 (cm)")
        ax.set_title(f"({'cd'[col]}) 滤波误差 — {tag}", fontsize=11)
        ax.grid(True, ls=":", alpha=0.6); ax.legend(fontsize=8, ncols=2)
        ax.set_yscale("log")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_real_obs_check.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
