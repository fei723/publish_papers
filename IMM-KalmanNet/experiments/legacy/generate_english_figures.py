import os
import sys

SRC_DIR = "/Users/shifei/Documents/git/mythesis/code/ch4_pose_estimation/imm_kalmannet"
OUT_DIR = "/tmp/en_figs_out"
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, SRC_DIR)

def patch_and_run(filename, replacements):
    path = os.path.join(SRC_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        code = f.read()

    # Override HERE and OUT_DIR and __file__
    code = code.replace(
        "HERE = os.path.dirname(os.path.abspath(__file__))",
        f'HERE = r"{SRC_DIR}"'
    )
    code = code.replace(
        'OUT_DIR = os.path.join(HERE, "results")',
        f'OUT_DIR = r"{OUT_DIR}"'
    )
    # Use publication serif font
    code = code.replace(
        '"Songti SC", "STSong", "PingFang SC", "Heiti TC", "Arial Unicode MS",',
        '"Times New Roman", "DejaVu Serif", "Liberation Serif",'
    )

    for old, new in replacements:
        if old not in code:
            print(f"[WARN] Replacement target not found in {filename}: {old!r}")
        code = code.replace(old, new)

    ns = {"__file__": path, "__name__": "__main__"}
    old_argv = sys.argv
    sys.argv = [path]
    try:
        exec(compile(code, path, "exec"), ns)
    finally:
        sys.argv = old_argv

print("=== 1/3 Running run_sim_cvct.py (English) ===")
patch_and_run("run_sim_cvct.py", [
    ('label="Origin（观测）"', 'label="Origin (Measurement)"'),
    ('label="True（真值）"', 'label="True"'),
    ('label="IMM-KFR（精确参数）"', 'label="IMM-KFR (Precise)"'),
    ('label="IMM-KFW（随机参数）"', 'label="IMM-KFW (Mismatched)"'),
    ('ax.set_xlabel("x 坐标 / m")', 'ax.set_xlabel("X Position (m)")'),
    ('ax.set_ylabel("y 坐标 / m")', 'ax.set_ylabel("Y Position (m)")'),
    ('axins.set_title(f"局部特写（t = {k_star * cc.T_SIM:.0f} s）"', 'axins.set_title(f"Zoomed Inset (t = {k_star * cc.T_SIM:.0f} s)"'),
    ('"X 方向滑动窗口 RMSE"', '"X-Direction Sliding-Window RMSE"'),
    ('"Y 方向滑动窗口 RMSE"', '"Y-Direction Sliding-Window RMSE"'),
    ('ax.set_xlabel("时间 / s")', 'ax.set_xlabel("Time (s)")'),
    ('ax.set_ylabel("RMSE / m（100s 滑动窗口）")', 'ax.set_ylabel("RMSE (m, 100 s window)")'),
    ('"X 方向累积 RMSE"', '"X-Direction Cumulative RMSE"'),
    ('"Y 方向累积 RMSE"', '"Y-Direction Cumulative RMSE"'),
    ('ax.set_ylabel("累积 RMSE / m")', 'ax.set_ylabel("Cumulative RMSE (m)")'),
    ('"X 方向稳态 RMSE 分布"', '"X-Direction Steady-State RMSE Distribution"'),
    ('"Y 方向稳态 RMSE 分布"', '"Y-Direction Steady-State RMSE Distribution"'),
    ('ax.set_ylabel("稳态 RMSE / m（对数坐标）")', 'ax.set_ylabel("Steady-State RMSE (m, log scale)")'),
])

print("=== 2/3 Running reproduce_paper.py (English) ===")
patch_and_run("reproduce_paper.py", [
    ('ax.set_xlabel("联合位置 RMSE / m")', 'ax.set_xlabel("Joint Position RMSE (m)")'),
    ('ax.set_ylabel("累积比例")', 'ax.set_ylabel("Cumulative Probability")'),
    ('ax.set_title("（a）50 条轨迹 RMSE 累积分布")', 'ax.set_title("(a) CDF of RMSE over 50 Trajectories")'),
    ('f"KN 优于 KFW：{win}/{len(r_kn)} 条"', 'f"IMM-KN outperforms IMM-KFW: {win}/{len(r_kn)}"'),
    ('ax.set_xlabel("IMM-KFW RMSE / m")', 'ax.set_xlabel("IMM-KFW RMSE (m)")'),
    ('ax.set_ylabel("IMM-KalmanNet RMSE / m")', 'ax.set_ylabel("IMM-KalmanNet RMSE (m)")'),
    ('ax.set_title("（b）逐轨迹配对对比")', 'ax.set_title("(b) Per-Trajectory Paired Comparison")'),
    ('ax.set_ylabel("横向位置 / m")', 'ax.set_ylabel("Lateral Position (m)")'),
    ('ax1.annotate("特写区间"', 'ax1.annotate("Zoomed Interval"'),
    ('ax1.set_title("（a）全程轨迹"', 'ax1.set_title("(a) Full Trajectory"'),
    ('ax2.set_xlabel("纵向位置 / m")', 'ax2.set_xlabel("Longitudinal Position (m)")'),
    ('ax2.set_title("（b）特写段（IMM-KFW 偏差峰值附近）"', 'ax2.set_title("(b) Zoomed Segment (Near IMM-KFW Peak Deviation)"'),
    ('ax.set_xlabel("时间 / s")', 'ax.set_xlabel("Time (s)")'),
    ('ax.set_ylabel("X+Y 联合误差 / m")', 'ax.set_ylabel("X+Y Joint Position Error (m)")'),
    ('title="粗线为 0.5s 滑动平均"', 'title="Bold: 0.5 s moving average"'),
])

print("=== 3/3 Running run_mj_planar_trained.py (English) ===")
patch_and_run("run_mj_planar_trained.py", [
    ('MODEL_NAMES = ["匀速直行 CV", "左转 CT+", "右转 CT−", "静止阻尼"]', 'MODEL_NAMES = ["CV", "CT+ (Left)", "CT- (Right)", "Damping (Stop)"]'),
    ('label="含噪观测"', 'label="Measurement"'),
    ('label="真值轨迹"', 'label="True"'),
    ('axt.set_title("（a）平面二维轨迹估计")', 'axt.set_title("(a) 2-D Planar Trajectory Estimation")'),
    ('axins.set_title(f"局部特写（t = {k_star * DT:.1f} s）"', 'axins.set_title(f"Zoomed Inset (t = {k_star * DT:.1f} s)"'),
    ('ax1.set_ylabel("位置误差 / cm")', 'ax1.set_ylabel("Position Error (cm)")'),
    ('ax1.set_title("（b）1s 滑动窗口位置误差")', 'ax1.set_title("(b) 1 s Sliding-Window Position Error")'),
    ('ax2.set_xlabel("时间 / s")', 'ax2.set_xlabel("Time (s)")'),
    ('ax2.set_ylabel("模型后验概率 $\\\\mu_j$")', 'ax2.set_ylabel("Posterior Model Probability $\\\\mu_j$")'),
    ('ax2.set_title(f"（c）模型概率与真实机动模态（背景色）— 识别准确率 {acc:.0f}%")', 'ax2.set_title(f"(c) Model Probabilities vs. True Modes (Shaded) — Accuracy: {acc:.1f}%")'),
])

print("=== ALL DONE ===")
