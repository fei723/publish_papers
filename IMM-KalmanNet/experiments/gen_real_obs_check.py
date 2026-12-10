# -*- coding: utf-8 -*-
"""
[最小验证·数据生成] scene_corridor 单条机动轨迹 + 真实 LiDAR-SLAM 定位观测

目的: 判断把论文实验的"真值+2cm白噪声"观测换成真实定位链路
     (mid360 点云 → FAST-LIO 里程计 → 先验地图 ICP 定位) 后,
     四方法 RMSE 相对关系是否如预期变化 (KFR 上界地位失效 / KN 优势扩大)。

与正式管线 (gen_mj_planar_traj.py) 的差异:
  - 场景: scene_corridor (有围墙/连廊实体, 先验地图来自 FAST_LIO_SAM 建图);
    机动计划为手工设计的安全路线 (随机计划会撞墙), seg 语义与正式管线一致
  - 直行段附加轻微航向保持 (|w|≤0.4 rad/s, 远小于 CT 的 2.0, 不破坏模型可分性;
    没有它转弯段的残余航向误差会让机器人漂进墙/柱)
  - SLAM 与定位同步驱动 (不用后台线程): 逐帧确定性, 结果可复现
  - 蒙特卡洛自由度 = mid360 非重复扫描的射线随机相位 (同一生成器跨轮次连续采样)

运行 (slash venv):
  /Users/shifei/Documents/code/slash_robot_control/venv/bin/python gen_real_obs_check.py

输出: data/mujoco/planar_real_obs_check.npz
  10Hz 字段 (N_MC, L): t10 / truth_x / truth_y / obs_x / obs_y /
                        odom_x / odom_y / fitness / seg10
"""
import math
import os
import sys
import time

import numpy as np

SLASH_ROOT = "/Users/shifei/Documents/code/slash_robot_control"
sys.path.insert(0, os.path.join(SLASH_ROOT, "experiments"))
sys.path.insert(0, os.path.join(SLASH_ROOT, "slam", "fastlio_sam_cpp"))
sys.path.insert(0, os.path.join(SLASH_ROOT, "slam"))
sys.path.insert(0, SLASH_ROOT)

from sim_core import SlashSim, DT                     # noqa: E402
import fastlio_sam                                    # noqa: E402
from mujoco_lidar import MjLidarWrapper, scan_gen     # noqa: E402
from o3d_localizer import Open3dLocalizer             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "mujoco", "planar_real_obs_check.npz")
CORRIDOR_XML = os.path.join(SLASH_ROOT, "assets", "mjcf", "scene_corridor.xml")
MAP_PCD = os.path.join(SLASH_ROOT, "experiments", "data", "slam_out", "GlobalMap.pcd")

T_TRAJ = 40.0
N_MC = 3                  # 最小验证: 3 次扫描相位实现
SLAM_START = 1.5          # 静置标定门限 (落地瞬态污染 IMU 重力标定)
LIDAR_PERIOD = 50         # 10Hz 扫描/记录
LOC_EVERY = 2             # 每 2 帧扫描做一次 ICP 定位 (0.2s, 同 test_localization)
EXTRINSIC_T = np.array([0.0, 0.065, 0.27])
HEAD_KP, HEAD_WMAX = 1.5, 0.4    # 直行段航向保持 (防撞墙, |w|≤0.4 << CT 2.0)

# 安全机动计划 (t_end, v, w, seg, 期望航向 or None):
#   seg: 0 静止 / 1 直行 / 2 左转 / 3 右转 — 语义同 gen_mj_planar_traj
#   路线 (经纯运动学验证, 全程 y∈[0,9.4] x∈[-0.4,0.4], 远离围墙/帘柱):
#   南区小圆 → 穿廊 → 廊内停 → 北区 540° 长右转掉头 (4.7s, 在原版段时长分布内)
#   → 南返穿廊 → 廊内停 → 续南返 → 南区左转小圆 → 静止
PLAN = [
    (2.0, 0.0, 0.0, 0, None),
    (6.5, 0.6, 0.0, 1, 0.0),          # 北上 y≈2.8
    (9.6, 0.35, +2.0, 2, None),       # 左转 360° 小圆 (南区)
    (15.8, 0.6, 0.0, 1, 0.0),         # 穿廊 y≈6.7
    (17.3, 0.0, 0.0, 0, None),        # 廊内静止 y≈7.2
    (20.6, 0.6, 0.0, 1, 0.0),         # 出廊 y≈9.0
    (25.3, 0.35, -2.0, 3, None),      # 北区 540° 长右转掉头 → 朝南
    (30.9, 0.6, 0.0, 1, math.pi),     # 南返穿廊 y≈5.8
    (32.4, 0.0, 0.0, 0, None),        # 廊内静止
    (35.4, 0.55, 0.0, 1, math.pi),    # 续南返 y≈4.2
    (38.5, 0.35, +2.0, 2, None),      # 南区左转 360° 收尾
    (40.0, 0.0, 0.0, 0, None),
]


def cmd_at(t):
    for t_end, v, w, seg, psi in PLAN:
        if t < t_end:
            return v, w, seg, psi
    return 0.0, 0.0, 0, None


def quat_to_yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_to_R(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def run_once(livox_gen, tag):
    """一次完整仿真: 控制 + 同步 SLAM 里程计 + 同步先验地图定位"""
    sim = SlashSim(xml=CORRIDOR_XML)
    imu_site = sim.m.site('imu').id

    cfg = fastlio_sam.Config()
    cfg.extrinsic_T = list(EXTRINSIC_T)
    cfg.extrinsic_est_en = False
    cfg.det_range = 30.0
    cfg.blind = 0.35
    cfg.odometry_only = True
    slam = fastlio_sam.FastLioSam(cfg)

    lidar = MjLidarWrapper(sim.m, site_name='lidar_site', backend='cpu',
                           cutoff_dist=30.0,
                           args={'bodyexclude': sim.m.body('base_link').id})
    loc = Open3dLocalizer(
        map_path=MAP_PCD, initial_pose=(0, 0, 0, 0, 0, 0),
        voxel_fine=0.05, obb_extent=(20.0, 20.0, 12.0),
        threshold_fitness_init=0.5, threshold_fitness=0.4,
        dis_updatemap=1.5, loc_interval=0.0)   # 限流由本脚本控制

    n_steps = int(round(T_TRAJ / DT))
    rec = {k: [] for k in ('t10', 'truth_x', 'truth_y', 'obs_x', 'obs_y',
                           'odom_x', 'odom_y', 'fitness', 'seg10')}
    imu0 = None
    scan_i = 0
    t0 = time.time()

    for i in range(n_steps):
        t = i * DT
        v, w, seg, psi = cmd_at(t)
        sim.target_vel = v
        if seg == 1 and psi is not None:
            # 直行段航向保持: 轻微修正 (不改 seg 语义, w 远小于 CT 标称 2.0)
            yaw = quat_to_yaw(sim.d.qpos[3:7])
            sim.target_yaw_rate = max(-HEAD_WMAX,
                                      min(HEAD_WMAX, HEAD_KP * wrap(psi - yaw)))
        else:
            sim.target_yaw_rate = w
        sim.step()

        if t >= SLAM_START and imu0 is None:
            imu0 = sim.d.site_xpos[imu_site].copy()
        if imu0 is None:
            continue
        slam.add_imu(sim.d.time, sim.d.sensor('gyro').data.copy(),
                     sim.d.sensor('acc').data.copy())

        if i % LIDAR_PERIOD == 0:
            th, ph = livox_gen.sample_ray_angles(downsample=12)
            dist = lidar.trace_rays(sim.d, th, ph)
            hit = dist > 0
            pts = lidar.get_hit_points()[hit]
            p4 = np.zeros((pts.shape[0], 4), dtype=np.float32)
            p4[:, :3] = pts
            slam.add_scan(sim.d.time, sim.d.time, p4)
            while slam.process():      # 同步排空 (确定性)
                pass
            sp = slam.latest_pose()
            if sp is not None:
                R = quat_to_R(sp[4], sp[5], sp[6], sp[7])
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = sp[1:4]
                loc.set_odom(T)
                loc.add_scan((pts + EXTRINSIC_T) @ R.T + T[:3, 3])
                scan_i += 1
                if scan_i % LOC_EVERY == 0:
                    loc.localize_once(now=sim.d.time)   # 同步 ICP (0.2s 一次)

                # ---- 10Hz 记录 (观测 = 定位输出; 初始化前记 NaN, 评估端裁剪) ----
                truth = sim.d.site_xpos[imu_site] - imu0
                if loc.initialized:
                    Tl = loc.pose_baselink2map()
                    ox, oy = Tl[0, 3], Tl[1, 3]
                else:
                    ox = oy = float('nan')
                rec['t10'].append(sim.d.time)
                rec['truth_x'].append(truth[0])
                rec['truth_y'].append(truth[1])
                rec['obs_x'].append(ox)
                rec['obs_y'].append(oy)
                rec['odom_x'].append(sp[1])
                rec['odom_y'].append(sp[2])
                rec['fitness'].append(loc.fitness)
                rec['seg10'].append(seg)

    st = loc.status()
    tx, ty = np.array(rec['truth_x']), np.array(rec['truth_y'])
    e = np.hypot(np.array(rec['obs_x']) - tx, np.array(rec['obs_y']) - ty)
    print(f"  [{tag}] {time.time() - t0:5.1f}s 墙钟 | 轨迹范围 "
          f"x[{tx.min():+.2f},{tx.max():+.2f}] y[{ty.min():+.2f},{ty.max():+.2f}] | "
          f"配准 {st['loc_count']} 拒 {st['reject_count']} | "
          f"定位误差 RMS {np.sqrt(np.nanmean(e ** 2)) * 100:.2f}cm "
          f"max {np.nanmax(e) * 100:.2f}cm")
    # 越界防呆 (撞墙会先体现为轨迹异常/误差爆炸)
    assert tx.min() > -3.2 and tx.max() < 3.2 and ty.min() > -1.3 and ty.max() < 11.2, \
        "轨迹超出 corridor 安全范围, 疑似撞墙!"
    return {k: np.asarray(v) for k, v in rec.items()}


def main():
    assert os.path.isfile(MAP_PCD), f"先验地图不存在: {MAP_PCD} (先跑一次建图)"
    print(f"计划时长 {T_TRAJ:.0f}s × {N_MC} 次扫描相位实现 (mid360 非重复扫描)")
    livox_gen = scan_gen.LivoxGenerator("mid360")   # 跨轮次连续采样 = 不同相位
    runs = [run_once(livox_gen, f"MC {r + 1}/{N_MC}") for r in range(N_MC)]

    L = min(len(r['t10']) for r in runs)
    out = {k: np.stack([r[k][:L] for r in runs]) for k in runs[0]}
    np.savez(OUT, **out)
    print(f"已保存 {OUT} (shape {N_MC}×{L} @10Hz)")


if __name__ == "__main__":
    main()
