# -*- coding: utf-8 -*-
"""
生成 MuJoCo 双轮足机器人平面二维机动轨迹集（训练集 + 测试集）

设计要点（针对模型可分辨性）:
  50Hz 下 ω=0.5rad/s 的单步横向差异仅约 0.5·v·ω·T² = 0.06mm, 远低于 2cm 观测噪声,
  IMM 似然无法区分模型, 模型概率必然退化。故:
    - 转弯角速度提升至 ±2.0 rad/s (实测机器人可稳定跟踪, 不倒)
    - 估计层降至 10Hz (对应 LiDAR / 视觉定位实际频率), 单步转角 11.5°,
      单步横向差异约 7mm, 与 2cm 噪声同量级 → 似然具备区分能力

轨迹构成: 每条 40s, 由随机机动段拼接
  机动模式: 0 静止 / 1 直行 / 2 左转 / 3 右转
  段时长 U[2.5, 5.0]s, 线速度 U[0.4, 0.9] m/s, 转弯角速度 ±U[1.7, 2.3] rad/s
  (指令转弯率随机、模型取标称 2.0, 构成真实的模型失配)

依赖 mujoco, 须用 slash_robot_control 自带 venv 运行:
    cd code/ch4_pose_estimation/imm_kalmannet
    /Users/shifei/Documents/code/slash_robot_control/venv/bin/python gen_mj_planar_traj.py

输出: data/mujoco/planar_train.npz  (N_TRAIN 条, 用于训练网络)
      data/mujoco/planar_test.npz   (N_TEST 条, 用于测试评估)
      字段均为 (n_traj, n_steps) 二维数组: t/base_x/base_y/yaw/yaw_rate/vel_cmd/yaw_cmd/seg
"""

import os
import sys
import time

import numpy as np

SLASH_ROOT = os.environ.get("SLASH_ROOT", "/Users/shifei/Documents/code/slash_robot_control")
sys.path.insert(0, os.path.join(SLASH_ROOT, "experiments"))
sys.path.insert(0, SLASH_ROOT)

from sim_core import SlashSim, DT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("IMM_DATA_DIR", os.path.join(HERE, "data", "mujoco"))

T_TRAJ = 40.0          # 每条轨迹时长 s
N_TRAIN = 30
N_TEST = 3
SEG_DUR = (2.5, 5.0)   # 机动段时长范围 s
VEL_RNG = (0.4, 0.9)   # 线速度范围 m/s
YAW_RNG = (1.7, 2.3)   # 转弯角速度幅值范围 rad/s
FIELDS = ("t", "base_x", "base_y", "yaw", "yaw_rate", "vel_cmd", "yaw_cmd", "seg")


def make_plan(rng):
    """随机拼接机动段, 返回 [(t_end, v, w, seg), ...] 覆盖 [0, T_TRAJ]"""
    plan = []
    t = 0.0
    prev = -1
    while t < T_TRAJ:
        dur = rng.uniform(*SEG_DUR)
        # 避免连续同模式, 保证模态切换充分
        choices = [s for s in (0, 1, 2, 3) if s != prev]
        seg = int(rng.choice(choices, p=_seg_prob(choices)))
        if seg == 0:
            v, w = 0.0, 0.0
        elif seg == 1:
            v, w = rng.uniform(*VEL_RNG), 0.0
        elif seg == 2:
            v, w = rng.uniform(*VEL_RNG), +rng.uniform(*YAW_RNG)
        else:
            v, w = rng.uniform(*VEL_RNG), -rng.uniform(*YAW_RNG)
        t = min(t + dur, T_TRAJ)
        plan.append((t, v, w, seg))
        prev = seg
    return plan


def _seg_prob(choices):
    """静止段权重降低(避免过多零速段), 其余等概率"""
    w = np.array([0.5 if c == 0 else 1.0 for c in choices], dtype=float)
    return w / w.sum()


def cmd_at(plan, t):
    for t_end, v, w, seg in plan:
        if t < t_end:
            return v, w, seg
    return plan[-1][1], plan[-1][2], plan[-1][3]


def quat_to_yaw(q):
    w, x, y, z = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run_one(sim, plan, n):
    """按机动计划仿真一条轨迹"""
    sim.reset()
    base = sim._base
    rec = {k: np.zeros(n) for k in FIELDS}
    for i in range(n):
        t = i * DT
        v, w, seg = cmd_at(plan, t)
        sim.target_vel = v
        sim.target_yaw_rate = w
        sim.step()
        rec["t"][i] = t
        rec["base_x"][i] = sim.d.xpos[base][0]
        rec["base_y"][i] = sim.d.xpos[base][1]
        rec["yaw"][i] = quat_to_yaw(sim.d.qpos[3:7])
        rec["yaw_rate"][i] = sim.d.qvel[5]
        rec["vel_cmd"][i] = v
        rec["yaw_cmd"][i] = w
        rec["seg"][i] = seg
    return rec


def gen_set(sim, n_traj, n_steps, seed0, tag):
    """生成一组轨迹并堆叠为 (n_traj, n_steps) 数组"""
    out = {k: np.zeros((n_traj, n_steps)) for k in FIELDS}
    t0 = time.time()
    for i in range(n_traj):
        rng = np.random.default_rng(seed0 + i)
        rec = run_one(sim, make_plan(rng), n_steps)
        for k in FIELDS:
            out[k][i] = rec[k]
        span = np.hypot(np.ptp(rec["base_x"]), np.ptp(rec["base_y"]))
        print(f"  [{tag} {i + 1:2d}/{n_traj}] 跨度 {span:5.1f} m, "
              f"末点 ({rec['base_x'][-1]:6.2f}, {rec['base_y'][-1]:6.2f}), "
              f"累计 {time.time() - t0:.0f}s")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_steps = int(round(T_TRAJ / DT))
    sim = SlashSim(render=False)
    print(f"每条轨迹 {T_TRAJ:.0f}s ({n_steps} 步 @ {1 / DT:.0f}Hz)\n")

    print(f"--- 训练集 {N_TRAIN} 条 ---")
    tr = gen_set(sim, N_TRAIN, n_steps, 100, "train")
    np.savez(os.path.join(OUT_DIR, "planar_train.npz"), **tr)

    print(f"\n--- 测试集 {N_TEST} 条 ---")
    te = gen_set(sim, N_TEST, n_steps, 900, "test")
    np.savez(os.path.join(OUT_DIR, "planar_test.npz"), **te)

    print(f"\n已保存 planar_train.npz ({N_TRAIN}×{n_steps}) "
          f"与 planar_test.npz ({N_TEST}×{n_steps})")


if __name__ == "__main__":
    main()
