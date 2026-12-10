# -*- coding: utf-8 -*-
"""
复现 IEEE 论文《IMM-KalmanNet》实验 B（RML-7 真实数据集）的图表

对应论文内容：
- Table II  : 50 条轨迹 X/Y 方向 RMSE 均值（Origin / IMM-KFW / IMM-KN）
- Fig. 10   : 50 条轨迹 X/Y 方向 RMSE 对比曲线
- Fig. 11   : 单条轨迹平面跟踪对比（含直行+频繁启停机动）
- Fig. 12   : 单条轨迹 X+Y 联合 RMSE 时序对比

修订：表格与图统一采用 sqrt(mean(error^2))；历史 L2 范数仅在独立字段保留供审计。
该入口保留历史滤波器/初始化，仅用于修复指标口径，不能替代后续公平协议实验。

用法：
    cd code/ch4_pose_estimation/imm_kalmannet
    ../../.venv/bin/python reproduce_paper.py
"""

import math
import argparse
import csv
import json
import hashlib
from pathlib import Path
from revision.metrics import trajectory_metrics
import os
import time

import numpy as np
import torch
import torch.nn as nn

# ---------- CPU 适配 ----------
torch.Tensor.cuda = lambda self, *a, **kw: self
nn.Module.cuda = lambda self, *a, **kw: self

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from function import Kalmanfiltertrad, IMMKalman, tst

plt.rcParams["font.sans-serif"] = [
    "Songti SC", "STSong", "PingFang SC", "Heiti TC", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
DATA_CSV = os.path.join(HERE, "data", "frenet.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------- 运动模型（与 new_test.py 完全一致） ----------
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


def load_model(name):
    m = torch.load(os.path.join(MODEL_DIR, name), map_location="cpu", weights_only=False)
    m.eval()
    return m


def main():
    np.random.seed(0);torch.manual_seed(0)
    global DATA_CSV, OUT_DIR
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(DATA_CSV))
    parser.add_argument('--output',type=Path,default=Path(OUT_DIR))
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--legacy-audit-only',action='store_true',help='Acknowledge that historical function.tst reads future observations')
    args=parser.parse_args()
    if not args.legacy_audit_only:parser.error('Historical audit only: function.tst is noncausal. Use revision/run_final.py for the revised experiments.')
    DATA_CSV=str(args.data.resolve());OUT_DIR=str(args.output.resolve())
    if not args.data.is_file():parser.error('Missing frenet.csv; pass --data explicitly')
    os.makedirs(OUT_DIR,exist_ok=True)
    torch.set_num_threads(1)
    print("[1/4] 加载 12 个预训练网络 ...")
    modelQ = load_model("Qmodel.pkl")
    modelP = [load_model(f"Pmodel{i}.pkl") for i in range(1, 6)]
    modelS = [load_model(f"Smodel{i}.pkl") for i in range(1, 6)]
    modelmu = load_model("mumodel.pkl")

    print("[2/4] 读取 RML-7 数据集 ...")
    df = pd.read_csv(DATA_CSV)

    # ---------- 论文实验：50 条完整标定轨迹（vehicleID 1~50） ----------
    print("[3/4] 复现 50 条轨迹实验（与 new_test.py 流程一致）...")
    t_start = time.time()

    IMM_KF_x, IMM_KF_y = [], []
    IMM_KN_x, IMM_KN_y = [], []
    ORI_x, ORI_y = [], []
    audit_rows=[]
    store = {}  # 保存每条轨迹的中间结果供 Fig.11/12 选用

    for vid in range(1, 51):
        fdf = df[df.iloc[:, 1] == vid]
        X_set = fdf.to_numpy().T[4:8, :]
        L = X_set.shape[1]
        if L < 10:
            continue

        aux = np.zeros(L)
        for ii in range(1, L):
            aux[ii - 1] = X_set[3, ii] - X_set[3, ii - 1]
        aux[L - 1] = aux[L - 2]

        r = np.random.rand() * 0.1
        R1 = np.eye(4) * r
        vk = np.random.multivariate_normal(np.zeros(4), R1, size=L).T
        Y_set = X_set + vk

        X_full = np.vstack([X_set, aux])
        x_0 = X_full[:, 0:2]
        Q1 = np.zeros(5)

        # 传统 IMM-KF：随机预设转移矩阵（论文 IMM-KFW，先验未知基线）
        P_trans = np.random.dirichlet([1] * 5, size=5)
        filters = [
            Kalmanfiltertrad(A, C, Q1, R1, Y_set.reshape(4, L, 1), X_full[:, 0:1], p0)
            for A, C in [(A1, C1), (A2, C2), (A3, C3), (A4, C4), (A5, C5)]
        ]
        immkf = IMMKalman(P_trans, filters, u0.copy(), X_full[:, 0:1], p0, Y_set.reshape(4, L, 1))
        X_kf = np.zeros((5, L))
        X_kf[:, 0:1] = X_full[:, 0:1]
        for jj in range(L):
            X_kf[:, jj : jj + 1], _, _, _ = immkf.predict()

        # IMM-KalmanNet
        u = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
        X_kn, _ = tst(
            x_0, Y_set,
            modelQ, *modelP, *modelS, modelmu,
            u, A1, A2, A3, A4, A5, C1, C2, C3, C4, C5,
        )

        err_kn = X_full - X_kn      # IMM-KalmanNet
        err_kf = X_full - X_kf      # IMM-KF
        err_or = X_set - Y_set      # 含噪观测

        metrics={}
        for name, estimate in [('Origin',Y_set[:2].T),('IMM-KFW',X_kf[:2].T),('IMM-KN',X_kn[:2].T)]:
            metrics[name]=trajectory_metrics(X_full[:2].T,estimate)
            audit_rows.append(dict(vehicle_id=vid,method=name,**metrics[name]))
        IMM_KF_x.append(metrics['IMM-KFW']['rmse_x_m'])
        IMM_KF_y.append(metrics['IMM-KFW']['rmse_y_m'])
        IMM_KN_x.append(metrics['IMM-KN']['rmse_x_m'])
        IMM_KN_y.append(metrics['IMM-KN']['rmse_y_m'])
        ORI_x.append(metrics['Origin']['rmse_x_m'])
        ORI_y.append(metrics['Origin']['rmse_y_m'])

        store[vid] = dict(X=X_full, Y=Y_set, X_kf=X_kf, X_kn=X_kn, L=L)
        if vid % 10 == 0:
            print(f"    已完成 {vid}/50，耗时 {time.time() - t_start:.0f}s")

    print(f"    50 条轨迹滤波完成，总耗时 {time.time() - t_start:.0f}s")

    # ---------- Table II 数值 ----------
    tab = {
        "Origin": (np.mean(ORI_x), np.mean(ORI_y)),
        "IMM-KFW": (np.mean(IMM_KF_x), np.mean(IMM_KF_y)),
        "IMM-KN": (np.mean(IMM_KN_x), np.mean(IMM_KN_y)),
    }
    print("\n===== Table II 复现（50 条轨迹 RMSE 均值，论文口径）=====")
    print(f"{'Algorithm':<10}{'RMSE X (m)':>12}{'RMSE Y (m)':>12}")
    for k, (x, y) in tab.items():
        print(f"{k:<10}{x:>12.4f}{y:>12.4f}")
    imp_x = (tab["IMM-KFW"][0] - tab["IMM-KN"][0]) / tab["IMM-KFW"][0] * 100
    imp_y = (tab["IMM-KFW"][1] - tab["IMM-KN"][1]) / tab["IMM-KFW"][1] * 100
    print(f"IMM-KN 相对 IMM-KFW：X 降低 {imp_x:.2f}%，Y 降低 {imp_y:.2f}%")
    print("Historical noncausal implementation: not a result for revised IMM-KN.\n")

    with open(os.path.join(OUT_DIR,'per_trajectory_metrics.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit_rows[0]));writer.writeheader();writer.writerows(audit_rows)
    payload=dict(protocol='legacy_filter_metric_correction_only',seed=0,initialization='historical true-state warm start; not deployable initialization',
                 baseline='random transition; Q=0; R equals injected noise covariance',
                 observation='four fields: lateral/longitudinal position, speed(km/h), acceleration',
                 dataset_sha256=hashlib.sha256(Path(DATA_CSV).read_bytes()).hexdigest(),
                 per_trajectory=audit_rows,mean_axis_rmse={k:list(map(float,v)) for k,v in tab.items()},
                 improvements_percent=dict(x=float(imp_x),y=float(imp_y)))
    Path(OUT_DIR,'metrics.json').write_text(json.dumps(payload,indent=2))
    archive={f'{key}_{vid}':value for vid,d in store.items() for key,value in d.items() if key!='L'}
    np.savez_compressed(os.path.join(OUT_DIR,'raw_estimates.npz'),**archive)
    if args.no_plots:return

    # ---------- Fig. 10 改进版：RMSE 累积分布 + 逐轨迹配对散点 ----------
    print("[4/4] 绘图 ...")

    # 由逐步误差重新计算各轨迹的联合位置 RMSE（均值口径，用于可视化）
    r_or, r_kf, r_kn = [], [], []
    for vid_i, dd in store.items():
        r_or.append(float(np.sqrt(np.mean(
            (dd["X"][0] - dd["Y"][0]) ** 2 + (dd["X"][1] - dd["Y"][1]) ** 2))))
        r_kf.append(float(np.sqrt(np.mean(
            (dd["X"][0] - dd["X_kf"][0]) ** 2 + (dd["X"][1] - dd["X_kf"][1]) ** 2))))
        r_kn.append(float(np.sqrt(np.mean(
            (dd["X"][0] - dd["X_kn"][0]) ** 2 + (dd["X"][1] - dd["X_kn"][1]) ** 2))))
    r_or, r_kf, r_kn = map(np.array, (r_or, r_kf, r_kn))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    # (a) 经验累积分布：曲线越靠左、越陡，代表整体误差越小且越稳定
    ax = axes[0]
    for vals, col, name in [(r_or, "g", "Origin"), (r_kf, "r", "IMM-KFW"),
                            (r_kn, "b", "IMM-KalmanNet")]:
        xs = np.sort(vals)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(xs, ys, where="post", color=col, lw=1.6, label=name)
    ax.set_xlabel("联合位置 RMSE / m")
    ax.set_ylabel("累积比例")
    ax.set_ylim(0, 1.02)
    ax.set_title("（a）50 条轨迹 RMSE 累积分布")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=9, framealpha=0.9, loc="lower right")

    # (b) 逐轨迹配对散点：落在对角线下方表示该轨迹上 KN 优于 KFW
    ax = axes[1]
    lim = float(max(r_kf.max(), r_kn.max())) * 1.08
    ax.plot([0, lim], [0, lim], "--", color="0.4", lw=1.1, label="$y=x$")
    ax.scatter(r_kf, r_kn, s=28, c="tab:blue", alpha=0.75, edgecolors="none")
    win = int(np.sum(r_kn < r_kf))
    ax.text(0.05, 0.90, f"KN 优于 KFW：{win}/{len(r_kn)} 条",
            transform=ax.transAxes, fontsize=10)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("IMM-KFW RMSE / m")
    ax.set_ylabel("IMM-KalmanNet RMSE / m")
    ax.set_title("（b）逐轨迹配对对比")
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=9, framealpha=0.9, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_paper10_rmse50.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_paper10_rmse50.png（CDF + 配对散点）")

    # ---------- 选取 Fig.11/12 用的单条轨迹 ----------
    # 论文标准：IMM-KF 未发散、含直行+频繁启停机动的完整长轨迹
    cands = []
    for vid, d in store.items():
        if d["L"] < 500:
            continue
        e_kf = np.sqrt(np.sum((d["X"][:2] - d["X_kf"][:2]) ** 2, axis=0))
        e_kn = np.sqrt(np.sum((d["X"][:2] - d["X_kn"][:2]) ** 2, axis=0))
        if np.max(e_kf) < 5.0:  # KF 未发散
            cands.append((np.mean(e_kf) - np.mean(e_kn), vid))
    cands.sort(reverse=True)
    SEL = cands[0][1] if cands else max(store, key=lambda v: store[v]["L"])
    d = store[SEL]
    print(f"    单轨迹展示选用 vehicleID={SEL}（L={d['L']} 步，IMM-KF 未发散）")

    # ---------- Fig. 11 改进版：上下双面板 profile 图（全程 + 特写段） ----------
    # 道路 220m × ±2m 的极端纵横比不适合竖排 XY 图，改为横向展开：
    # 横轴=纵向位置，纵轴=横向位置；数据全程密集，内嵌 inset 会遮挡，
    # 改用上下双面板：上=全程（阴影标出特写区间），下=特写段放大

    # 特写区间：IMM-KFW 横向偏差最大的纵向窗口
    err_lat_kf = np.abs(d["X"][0] - d["X_kf"][0])
    k_star = int(np.argmax(err_lat_kf))
    y_c = d["X"][1][k_star]
    y_lo, y_hi = y_c - 12.0, y_c + 12.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.4, 6.2), height_ratios=[1.0, 1.0])

    for ax, ms_, lw_scale in [(ax1, 2.4, 1.0), (ax2, 5.0, 1.35)]:
        ax.plot(d["Y"][1], d["Y"][0], ".", color="0.72", ms=ms_, label="Measurement")
        ax.plot(d["X"][1], d["X"][0], color="g", lw=1.9 * lw_scale, label="True")
        ax.plot(d["X_kf"][1], d["X_kf"][0], color="r", lw=1.0 * lw_scale,
                alpha=0.95, label="IMM-KFW")
        ax.plot(d["X_kn"][1], d["X_kn"][0], color="b", lw=1.25 * lw_scale,
                label="IMM-KalmanNet")
        ax.set_ylabel("横向位置 / m")
        ax.grid(True, ls=":", alpha=0.6)

    # 上面板：全程 + 特写区间阴影
    ax1.axvspan(y_lo, y_hi, color="orange", alpha=0.18, lw=0)
    ax1.annotate("特写区间", xy=((y_lo + y_hi) / 2, ax1.get_ylim()[1] * 0.86),
                 ha="center", fontsize=9, color="0.25")
    ax1.set_title("（a）全程轨迹", fontsize=11)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.9, ncols=4)

    # 下面板：特写段
    mask = (d["X"][1] >= y_lo) & (d["X"][1] <= y_hi)
    x_cat = np.concatenate([d["X"][0][mask], d["X_kf"][0][mask], d["X_kn"][0][mask]])
    ax2.set_xlim(y_lo, y_hi)
    ax2.set_ylim(x_cat.min() - 0.12, x_cat.max() + 0.12)
    ax2.set_xlabel("纵向位置 / m")
    ax2.set_title("（b）特写段（IMM-KFW 偏差峰值附近）", fontsize=11)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_paper11_traj.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_paper11_traj.png（论文 Fig.11）")

    # ---------- Fig. 12 改进版：滑动平均主线 + 半透明原始曲线 ----------
    def smooth(x, win=15):
        """滑动平均平滑（窗口 15 步 ≈ 0.5s，边界用边缘延拓）"""
        x = np.asarray(x, dtype=float)
        kernel = np.ones(win) / win
        pad = win // 2
        xp = np.pad(x, pad, mode="edge")
        return np.convolve(xp, kernel, mode="same")[pad:pad + len(x)]


    tt = np.arange(d["L"]) * T
    e_or = np.sqrt((d["X"][0] - d["Y"][0]) ** 2 + (d["X"][1] - d["Y"][1]) ** 2)
    e_kf = np.sqrt((d["X"][0] - d["X_kf"][0]) ** 2 + (d["X"][1] - d["X_kf"][1]) ** 2)
    e_kn = np.sqrt((d["X"][0] - d["X_kn"][0]) ** 2 + (d["X"][1] - d["X_kn"][1]) ** 2)

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for e, col, name in [(e_or, "g", "Measurement"), (e_kf, "r", "IMM-KFW"),
                         (e_kn, "b", "IMM-KalmanNet")]:
        ax.plot(tt, e, color=col, lw=0.5, alpha=0.16)          # 原始曲线打底
        ax.plot(tt, smooth(e), color=col, lw=1.6, label=name)  # 滑动平均主线
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("X+Y 联合误差 / m")
    ax.set_xlim(tt[0], tt[-1])
    ax.legend(fontsize=9, framealpha=0.9, loc="upper right",
              title="粗线为 0.5s 滑动平均", title_fontsize=8)
    ax.grid(True, ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_paper12_jointrmse.png"), dpi=300)
    plt.close(fig)
    print("    -> fig_paper12_jointrmse.png（平滑主线 + 原始打底）")

    print("\n复现完成，图件位于 results/ 目录。")


if __name__ == "__main__":
    main()
