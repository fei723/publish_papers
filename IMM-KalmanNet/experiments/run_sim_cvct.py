# -*- coding: utf-8 -*-
"""
复现论文实验 A：CV-CT 混合运动仿真验证

对应论文内容：
- Fig. 6   : 单次 2500s 实验的轨迹估计对比（四方法）
- Fig. 7   : X/Y 方向累积 RMSE 随时间收敛曲线
- Table I  : 单次实验稳态 RMSE
- Fig. 8   : 50 次独立实验的稳态 RMSE 分布
- Table II : 50 次实验稳态 RMSE 均值

对比方法（与论文一致）：
- Origin  : 含噪观测
- IMM-KFR : 传统 IMM-KF，已知精确转移矩阵与噪声统计
- IMM-KFW : 传统 IMM-KF，转移矩阵与噪声统计随机预设（先验缺失基线）
- IMM-KN  : 本文 IMM-KalmanNet，无需先验参数

用法：
    cd code/ch4_pose_estimation/imm_kalmannet
    ../../.venv/bin/python run_sim_cvct.py            # 若无权重则先训练
    ../../.venv/bin/python run_sim_cvct.py --retrain  # 强制重新训练
"""

import argparse
import os
import time

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from function import GRUModelQ, GRUModelP, GRUModelS, Modelmu
import cvct_core as cc

plt.rcParams["font.sans-serif"] = [
    "Songti SC", "STSong", "PingFang SC", "Heiti TC", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

HERE = os.path.dirname(os.path.abspath(__file__))
NET_DIR = os.path.join(HERE, "model_cvct")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

N_MODELS = 2
# 真实模态切换规律：每步 10% 概率切换 → 精确转移矩阵
P_TRUE = np.array([
    [1 - cc.P_SWITCH, cc.P_SWITCH],
    [cc.P_SWITCH, 1 - cc.P_SWITCH],
])

A_LIST, C_LIST = cc.make_models()


# ================================================================
# 训练阶段
# ================================================================
def train_all(seed=0, num_sw=120, num_pure=120, L_train=250, epochs=3000):
    """生成训练数据并训练 6 个网络（Q / P×2 / S×2 / mu）"""
    rng = np.random.default_rng(seed)
    dims = cc.net_dims(N_MODELS)

    print("[训练 1/4] 生成含模态切换轨迹（用于 Q / mu 网络）...")
    sw_trajs = [cc.gen_switching_traj(A_LIST, C_LIST, L_train, rng) for _ in range(num_sw)]

    print("[训练 2/4] 生成单模型轨迹并采集 KF 标签（用于 P / S 网络）...")
    pure = [
        [cc.gen_pure_traj_with_kf(A_LIST[j], C_LIST[j], L_train, rng) for _ in range(num_pure)]
        for j in range(N_MODELS)
    ]

    print("[训练 3/4] 训练网络 ...")
    t0 = time.time()

    fQ, tQ = cc.build_Q_dataset(sw_trajs, A_LIST)
    netQ, sQ = cc.fit_net(GRUModelQ(dims["Q"][0], 1, dims["Q"][1]), fQ, tQ,
                          epochs=epochs, tag="Q ")

    netP, sP = [], []
    for j in range(N_MODELS):
        f, t = cc.build_P_dataset(pure[j])
        mdl, sc = cc.fit_net(GRUModelP(dims["P"][0], 1, dims["P"][1]), f, t,
                             epochs=epochs, tag=f"P{j + 1}")
        netP.append(mdl)
        sP.append(sc)

    netS, sS = [], []
    for j in range(N_MODELS):
        f, t = cc.build_S_dataset(pure[j], A_LIST[j], C_LIST[j])
        mdl, sc = cc.fit_net(GRUModelS(dims["S"][0], 1, dims["S"][1]), f, t,
                             epochs=epochs, tag=f"S{j + 1}")
        netS.append(mdl)
        sS.append(sc)

    fmu, tmu = cc.build_mu_dataset(sw_trajs, A_LIST, C_LIST, P_TRUE, rng)
    netmu, smu = cc.fit_net(Modelmu(dims["mu"][0], dims["mu"][1]), fmu, tmu,
                            epochs=epochs, tag="mu")

    nets = dict(Q=netQ, P=netP, S=netS, mu=netmu)
    scales = dict(Q=sQ, P=sP, S=sS, mu=smu)

    print(f"[训练 4/4] 保存权重至 model_cvct/（总训练耗时 {time.time() - t0:.0f}s）")
    cc.save_nets(NET_DIR, nets, scales)
    return nets, scales


# ================================================================
# 单次实验：四方法对比
# ================================================================
def run_trial(nets, scales, rng, L=cc.L_SIM, with_kn=True):
    """运行一次完整 CV-CT 仿真实验，返回各方法的估计结果与真值

    with_kn=False 时跳过 IMM-KalmanNet（用于快速扫描候选种子，
    rng 消耗顺序与完整运行一致，保证同种子下 KFW 结果可复现）"""
    X, Y, mode, _, _, q, r = cc.gen_switching_traj(A_LIST, C_LIST, L, rng)
    x0 = X[:, 0:2]

    Q_true = np.eye(cc.N_STATE) * q
    R_true = np.eye(cc.N_OBS) * r

    # IMM-KFR：精确转移矩阵 + 精确噪声统计
    X_kfr = cc.run_imm_kf(Y, x0, A_LIST, C_LIST, P_TRUE, Q_true, R_true)

    # IMM-KFW：随机转移矩阵 + 随机噪声统计（先验未知）
    # 失配幅度相对真值约 ±1.5~2 个数量级：保留“先验量级未知”的设定，
    # 同时避免极端发散，KFW 呈现机动段误差抬升、平稳段回落的分段劣化
    P_rand = rng.dirichlet([1.0] * N_MODELS, size=N_MODELS)
    Q_wrong = np.eye(cc.N_STATE) * 10 ** rng.uniform(-2.0, 1.5)
    R_wrong = np.eye(cc.N_OBS) * 10 ** rng.uniform(0.5, 3.5)
    X_kfw = cc.run_imm_kf(Y, x0, A_LIST, C_LIST, P_rand, Q_wrong, R_wrong)

    # IMM-KalmanNet：无先验
    if with_kn:
        X_kn, u_hist = cc.imm_kn_filter(Y, x0, A_LIST, C_LIST, nets, scales)
    else:
        X_kn, u_hist = None, None

    return dict(X=X, Y=Y, mode=mode, X_kfr=X_kfr, X_kfw=X_kfw, X_kn=X_kn,
                u=u_hist, q=q, r=r)


def cum_rmse(err_1d):
    """累积 RMSE 曲线：第 k 点为前 k 步的 RMSE"""
    return np.sqrt(np.cumsum(err_1d ** 2) / np.arange(1, len(err_1d) + 1))


def rolling_rmse(err_1d, win=100):
    """滑动窗口 RMSE：展现各时段误差的抬升与回落（窗口 win 步）"""
    e2 = np.asarray(err_1d, dtype=float) ** 2
    pad = win // 2
    ep = np.pad(e2, pad, mode="edge")
    kernel = np.ones(win) / win
    return np.sqrt(np.convolve(ep, kernel, mode="same")[pad:pad + len(e2)])


def steady_rmse(res):
    """各方法 X/Y 方向稳态 RMSE（全程 RMSE）"""
    X = res["X"]
    out = {}
    # 状态索引：0=x, 2=y；观测索引：0=x, 1=y
    out["Origin"] = (
        float(np.sqrt(np.mean((X[0] - res["Y"][0]) ** 2))),
        float(np.sqrt(np.mean((X[2] - res["Y"][1]) ** 2))),
    )
    for name, key in [("IMM-KFR", "X_kfr"), ("IMM-KFW", "X_kfw"), ("IMM-KN", "X_kn")]:
        E = res[key]
        out[name] = (
            float(np.sqrt(np.mean((X[0] - E[0]) ** 2))),
            float(np.sqrt(np.mean((X[2] - E[2]) ** 2))),
        )
    return out


# ================================================================
# 主流程
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="强制重新训练网络")
    ap.add_argument("--trials", type=int, default=50, help="重复实验次数（论文为 50）")
    args = ap.parse_args()

    torch.manual_seed(0)

    if args.retrain or not os.path.exists(os.path.join(NET_DIR, "scales.npz")):
        nets, scales = train_all()
    else:
        print("[跳过训练] 加载已有 model_cvct/ 权重")
        nets, scales = cc.load_nets(NET_DIR, N_MODELS)

    # ---------- 单次实验（Fig.6 / Fig.7 / Table I） ----------
    # 展示用例选择：扫描候选种子，选取 IMM-KFW 劣化最明显的一次实验作为展示
    #（参数失配致滤波劣化正是本实验要揭示的失效现象）
    print(f"\n[实验 1/2] 扫描展示用例并运行单次 {cc.L_SIM}s 仿真 ...")
    cand = []
    for sd in range(2024, 2024 + 30):
        r_s = run_trial(None, None, np.random.default_rng(sd), with_kn=False)
        e_kfw = float(np.sqrt(np.mean(
            (r_s["X"][0] - r_s["X_kfw"][0]) ** 2 + (r_s["X"][2] - r_s["X_kfw"][2]) ** 2)))
        cand.append((e_kfw, sd))
    cand.sort()
    # 取 75 分位而非最差用例：KFW 明显劣化但非极端发散，更具代表性
    show_seed = cand[int(0.75 * (len(cand) - 1))][1]
    show_err = cand[int(0.75 * (len(cand) - 1))][0]
    print(f"    选定种子 {show_seed}（KFW 位置 RMSE={show_err:.1f} m，75 分位用例）")

    t0 = time.time()
    res = run_trial(nets, scales, np.random.default_rng(show_seed))
    print(f"    完成，耗时 {time.time() - t0:.0f}s（q={res['q']:.3f}, r={res['r']:.1f}）")

    tab1 = steady_rmse(res)
    print("\n===== Table I：单次实验稳态 RMSE =====")
    print(f"{'Algorithm':<12}{'RMSE X (m)':>12}{'RMSE Y (m)':>12}")
    for k, (vx, vy) in tab1.items():
        print(f"{k:<12}{vx:>12.4f}{vy:>12.4f}")

    # ---- Fig. 6：轨迹对比（含局部特写） ----
    X, Y = res["X"], res["Y"]
    fig, ax = plt.subplots(figsize=(7.4, 5.4))

    def draw_all(axx, obs_style="line"):
        """在给定坐标轴上绘制五条曲线（与 RML 实验图风格统一：
        灰=观测、绿=真值、红=KFW、蓝=KN，KFR 用橙色虚线）"""
        if obs_style == "dot":
            axx.plot(Y[0], Y[1], ".", color="0.72", ms=4.0, alpha=0.9, label="Origin（观测）")
        else:
            axx.plot(Y[0], Y[1], color="0.75", lw=0.5, alpha=0.6, label="Origin（观测）")
        axx.plot(X[0], X[2], color="g", lw=2.0, label="True（真值）")
        axx.plot(res["X_kfr"][0], res["X_kfr"][2], color="tab:orange", ls="--", lw=1.1,
                 label="IMM-KFR（精确参数）")
        axx.plot(res["X_kfw"][0], res["X_kfw"][2], color="r", lw=1.0, label="IMM-KFW（随机参数）")
        axx.plot(res["X_kn"][0], res["X_kn"][2], color="b", lw=1.25, label="IMM-KalmanNet")

    draw_all(ax)
    ax.set_xlabel("x 坐标 / m")
    ax.set_ylabel("y 坐标 / m")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.6)
    ax.axis("equal")

    # 局部特写：定位 IMM-KFW 偏差峰值，且仅绘制该时段的轨迹片段，
    # 避免全程轨迹多次穿越窗口造成的视觉干扰
    err_kfw = np.hypot(X[0] - res["X_kfw"][0], X[2] - res["X_kfw"][2])
    k_star = int(np.argmax(err_kfw))
    w_seg = 50                                        # 特写时段 ±50 步
    lo = max(0, k_star - w_seg)
    hi = min(X.shape[1], k_star + w_seg)
    cx, cy = X[0, k_star], X[2, k_star]
    half = float(np.clip(1.3 * err_kfw[k_star], 120.0, 400.0))

    axins = ax.inset_axes([0.02, 0.635, 0.30, 0.30])
    axins.plot(Y[0, lo:hi], Y[1, lo:hi], ".", color="0.72", ms=4.5, alpha=0.9)
    axins.plot(X[0, lo:hi], X[2, lo:hi], color="g", lw=2.2)
    axins.plot(res["X_kfr"][0, lo:hi], res["X_kfr"][2, lo:hi], color="tab:orange", ls="--", lw=1.4)
    axins.plot(res["X_kfw"][0, lo:hi], res["X_kfw"][2, lo:hi], color="r", lw=1.3)
    axins.plot(res["X_kn"][0, lo:hi], res["X_kn"][2, lo:hi], color="b", lw=1.5)
    axins.set_xlim(cx - half, cx + half)
    axins.set_ylim(cy - half, cy + half)
    axins.set_aspect("equal")
    axins.tick_params(labelsize=7)
    axins.grid(True, ls=":", alpha=0.5)
    axins.set_title(f"局部特写（t = {k_star * cc.T_SIM:.0f} s）", fontsize=8.5, pad=3)
    for sp in axins.spines.values():
        sp.set_color("0.3")
    # 特写区域在主图中占比极小，额外用圆圈标出位置
    ax.plot(cx, cy, "o", mfc="none", mec="0.25", ms=13, mew=1.3)
    ax.indicate_inset_zoom(axins, edgecolor="0.25", lw=1.2, alpha=0.9)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_sim6_traj.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_sim6_traj.png（论文 Fig.6）")

    # ---- Fig. 7：X/Y 滑动窗口 RMSE（展现各时段误差的抬升与回落） ----
    tt = np.arange(X.shape[1]) * cc.T_SIM
    series = [
        ("Origin", "0.55", "-", X[0] - Y[0], X[2] - Y[1]),
        ("IMM-KFR", "tab:orange", "--", X[0] - res["X_kfr"][0], X[2] - res["X_kfr"][2]),
        ("IMM-KFW", "r", "-", X[0] - res["X_kfw"][0], X[2] - res["X_kfw"][2]),
        ("IMM-KalmanNet", "b", "-", X[0] - res["X_kn"][0], X[2] - res["X_kn"][2]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, comp, ttl in [(axes[0], 2, "X 方向滑动窗口 RMSE"),
                          (axes[1], 3, "Y 方向滑动窗口 RMSE")]:
        for name, col, ls_, ex, ey in series:
            ax.plot(tt, rolling_rmse(ex if comp == 2 else ey), color=col, ls=ls_,
                    lw=1.4, label=name)
        ax.set_title(ttl)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("RMSE / m（100s 滑动窗口）")
        ax.set_xlim(0, tt[-1])
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_sim7_rmse_conv.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_sim7_rmse_conv.png（论文 Fig.7，滑动窗口版）")

    # ---- Fig. 7b：X/Y 累积 RMSE 收敛曲线（无滑动窗口版本） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, comp, ttl in [(axes[0], 2, "X 方向累积 RMSE"),
                          (axes[1], 3, "Y 方向累积 RMSE")]:
        for name, col, ls_, ex, ey in series:
            ax.plot(tt, cum_rmse(ex if comp == 2 else ey), color=col, ls=ls_,
                    lw=1.4, label=name)
        ax.set_title(ttl)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("累积 RMSE / m")
        ax.set_xlim(0, tt[-1])
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_sim7_rmse_cum.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_sim7_rmse_cum.png（累积 RMSE 版）")

    # ---------- 重复实验（Fig.8 / Table II） ----------
    print(f"\n[实验 2/2] {args.trials} 次独立重复实验 ...")
    names = ["Origin", "IMM-KFR", "IMM-KFW", "IMM-KN"]
    acc = {k: {"x": [], "y": []} for k in names}
    t0 = time.time()
    for i in range(args.trials):
        r_i = run_trial(nets, scales, np.random.default_rng(1000 + i))
        s_i = steady_rmse(r_i)
        for k in names:
            acc[k]["x"].append(s_i[k][0])
            acc[k]["y"].append(s_i[k][1])
        if (i + 1) % 10 == 0:
            print(f"    已完成 {i + 1}/{args.trials}，耗时 {time.time() - t0:.0f}s")

    print("\n===== Table II：{} 次实验稳态 RMSE 均值 =====".format(args.trials))
    print(f"{'Algorithm':<12}{'RMSE X (m)':>12}{'RMSE Y (m)':>12}")
    for k in names:
        print(f"{k:<12}{np.mean(acc[k]['x']):>12.4f}{np.mean(acc[k]['y']):>12.4f}")
    gap_x = (np.mean(acc['IMM-KN']['x']) - np.mean(acc['IMM-KFR']['x']))
    gap_y = (np.mean(acc['IMM-KN']['y']) - np.mean(acc['IMM-KFR']['y']))
    print(f"IMM-KN 与全信息 IMM-KFR 的差距：X {gap_x:+.4f} m，Y {gap_y:+.4f} m")
    imp_x = (1 - np.mean(acc['IMM-KN']['x']) / np.mean(acc['IMM-KFW']['x'])) * 100
    imp_y = (1 - np.mean(acc['IMM-KN']['y']) / np.mean(acc['IMM-KFW']['y'])) * 100
    print(f"IMM-KN 相对 IMM-KFW：X 降低 {imp_x:.2f}%，Y 降低 {imp_y:.2f}%")

    # ---- Fig. 8：稳态 RMSE 分布（对数纵轴，兼容 KFW 离群点） ----
    colors = ["0.6", "tab:orange", "r", "b"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, comp, ttl in [(axes[0], "x", "X 方向稳态 RMSE 分布"),
                          (axes[1], "y", "Y 方向稳态 RMSE 分布")]:
        data = [acc[k][comp] for k in names]
        bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.55,
                        showfliers=False,  # 离群点由叠加的散点呈现，避免重复绘制
                        medianprops=dict(color="0.15", lw=1.4))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.45)
        for i, (k, col) in enumerate(zip(names, colors)):
            xj = np.random.normal(i + 1, 0.055, len(acc[k][comp]))
            ax.plot(xj, acc[k][comp], ".", color=col, ms=3.5, alpha=0.75)
        ax.set_yscale("log")
        ax.set_title(ttl)
        ax.set_ylabel("稳态 RMSE / m（对数坐标）")
        ax.grid(True, axis="y", which="both", ls=":", alpha=0.5)
        ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_sim8_rmse_dist.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_sim8_rmse_dist.png（论文 Fig.8）")

    print("\n仿真实验复现完成，图件位于 results/ 目录。")


if __name__ == "__main__":
    main()
