"""Plot logged CV/CT development losses and validation diagnostics, without evaluation.

Usage: python IMM-KalmanNet/experiments/development/exp1/plot_training.py
Only training.json / validation JSON files are read; no checkpoint or test data is loaded.
Raw losses are logged once per 100 updates, not epoch averages. Never pool losses
with different objectives or normalization. Output includes loss CSV and source hashes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / 'comparison_suite/runs'
SEEDS = (17, 29, 41)
COLORS = ('#0F4C81', '#0D9488', '#C84B31')
SOURCES = {}


def read(path):
    SOURCES[str(path.relative_to(HERE.parents[3]))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    # Actual SimSun/TNR may be installed on the Mac. Linux uses serif CJK and Tinos.
    latin = next((n for n in ('Times New Roman', 'Tinos', 'DejaVu Serif') if n in available), 'DejaVu Serif')
    cjk = next((n for n in ('SimSun', 'Noto Serif CJK SC', 'Noto Sans CJK SC') if n in available), None)
    plt.rcParams.update({'font.family': [latin] + ([cjk] if cjk else []),
        'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#374151', 'axes.linewidth': .8,
        'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white'})
    return {'latin': latin, 'chinese': cjk}


def grid(ax):
    ax.grid(True, color='#E5E7EB', linestyle='--', linewidth=.6, alpha=.8)
    ax.set_axisbelow(True)


def points(history, field, positive=False):
    return [(h['step'], float(h[field])) for h in history
            if h.get(field) is not None and np.isfinite(h[field])
            and (not positive or h[field] > 0)]


def line(ax, history, field, **kwargs):
    p = points(history, field)
    if p:
        ax.plot(*np.array(p).T, **kwargs)


def save(fig, output, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=RUNS)
    p.add_argument('--output', type=Path, default=HERE / 'reports/training_review_20261211')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    fonts = style()
    original = a.runs / 'exp1_cvct_development_20261211'
    v2 = a.runs / 'exp1_cvct_development_v2_20261211'
    fixed = a.runs / 'exp1_cvct_split_fullstate_v3_20261211'
    raw, summary = [], []
    official = {}
    # One panel per objective; neither full-state SmoothL1 nor teacher MSE is
    # numerically comparable to KalmanNet's position MSE.
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4), constrained_layout=True)
    for row, (method, folder, title, loss_name) in enumerate([
        ('knet', v2, 'KalmanNet', '归一化位置 MSE'),
        ('split', fixed, 'Split-KalmanNet（修复后）', '归一化全状态 SmoothL1')]):
        for seed, color in zip(SEEDS, COLORS):
            d = read(folder / f'{method}_seed{seed}/training.json'); h = d['history']
            official[method, seed] = d
            line(axes[row, 0], h, 'loss', color=color, linewidth=1.5, marker='.', label=f'Seed {seed}')
            # Early initialization is enormous/nonfinite; show all positive samples
            # in the repair figure and explicitly label this diagnostic zoom.
            hv = [r for r in h if r['step'] >= 400]
            line(axes[row, 1], hv, 'validation_position_rmse_m', color=color, linewidth=1.6, marker='.', label=f'Seed {seed}')
            best = next(r for r in h if r['step'] == d['best_step'])
            axes[row, 1].scatter(best['step'], best['validation_position_rmse_m'],
                                 marker='*', s=75, color=color, edgecolors='white', linewidth=.5, zorder=4)
            values = dict(points(h, 'validation_position_rmse_m'))
            summary.append({'method': method, 'seed': seed, 'best_step': d['best_step'],
                'best_validation_600_rmse_m': best['validation_position_rmse_m'],
                'validation_1000_rmse_m': values.get(1000), 'validation_1500_rmse_m': values.get(1500),
                'best_at_budget_end': d['best_step'] == h[-1]['step']})
            for r in h:
                raw.append(dict(run=folder.name, method=method, seed=seed, head='', **r))
        axes[row, 0].set_title(f'{title}：训练损失')
        axes[row, 0].set_ylabel(loss_name); axes[row, 0].set_yscale('log')
        axes[row, 1].set_title(f'{title}：验证误差（400 步以后）')
        axes[row, 1].set_ylabel('位置 RMSE / m（每条前 600 帧）')
        for ax in axes[row]:
            grid(ax); ax.set_xlabel('参数更新次数'); ax.legend(frameon=False)
    fig.suptitle('当前可用模型 · 三随机种子 · 原始记录点（每 100 步一次）', fontsize=11)
    save(fig, a.output, '01_official_loss_validation')

    # Six internally supervised heads, kept separate and labelled as teacher losses.
    names = {'Q': 'Q：过程噪声', 'mu': 'μ：混合联合量', 'P0': 'P₀：分支 0',
             'P1': 'P₁：分支 1', 'S0': 'S₀：分支 0', 'S1': 'S₁：分支 1'}
    for window in (10, 1):
        records = {s: read(original / f'original_window{window}_seed{s}/training.json') for s in SEEDS}
        keys = list(records[17]['history'])
        fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.5), constrained_layout=True)
        for ax, key in zip(axes.flat, keys):
            for seed, color in zip(SEEDS, COLORS):
                h = records[seed]['history'][key]
                line(ax, h, 'loss', color=color, linewidth=1.3, label=f'{seed} 训练')
                line(ax, h, 'validation_loss', color=color, linestyle='--', linewidth=1.4, label=f'{seed} 验证')
                for r in h:
                    raw.append(dict(run=original.name, method=f'original_window{window}', seed=seed, head=key, **r))
            ax.set_title(names.get(key, key)); ax.set_yscale('log'); grid(ax)
            ax.set_xlabel('参数更新次数'); ax.set_ylabel('归一化教师目标 MSE')
        axes.flat[0].legend(ncol=2, frameon=False)
        fig.suptitle(f'IMM-KN 原路线：窗口 {window} · 各子网络独立监督损失\n实线：训练批次；虚线：固定验证样本；μ 网络两组均使用单帧输入', fontsize=10.5)
        save(fig, a.output, f'02_immkn_window{window}_heads')

    # Retain failed/obsolete curves as a separate diagnostic, never as eligible baselines.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for j, (folder, title) in enumerate([(v2, '旧位置监督（已作废）'), (fixed, '全状态监督（修复后）')]):
        for seed, color in zip(SEEDS, COLORS):
            d = read(folder / f'split_seed{seed}/training.json'); h = d['history']
            line(axes[j], h, 'validation_position_rmse_m', color=color, marker='.', linewidth=1.5, label=f'Seed {seed}')
            missing = [r['step'] for r in h if r.get('validation_position_rmse_m') is None]
            if missing:
                axes[j].plot(missing, [0.98 - .045 * SEEDS.index(seed)] * len(missing),
                    transform=axes[j].get_xaxis_transform(), linestyle='none', marker='x', color=color)
            failure = folder / f'split_seed{seed}/FAILURE.json'
            if failure.exists():
                f = read(failure)
                if f.get('step') is not None: axes[j].axvline(f['step'], color=color, linestyle=':', alpha=.7)
        axes[j].set_yscale('log'); grid(axes[j]); axes[j].legend(frameon=False)
        axes[j].set_title(title); axes[j].set_xlabel('参数更新次数')
        axes[j].set_ylabel('验证位置 RMSE / m（对数坐标）')
    fig.suptitle('Split 损失适配修复诊断 · × 表示非有限验证输出，竖虚线表示训练失败', fontsize=10.5)
    save(fig, a.output, '03_split_repair_diagnostic')

    # All entries below use identical validation trajectories and first600 horizon.
    val = read(original / 'validation_original.json')['rows']
    order = ['Calibrated_IMM', 'Adaptive_IMM', 'Mixing_only', 'Cov_only', 'Full_window10', 'Full_frame1', 'knet', 'split']
    labels = ['Calibrated\nIMM', 'Adaptive\nIMM', 'Mixing-only', 'Cov-only', 'IMM-KN\nWindow 10', 'IMM-KN\nFrame 1', 'KalmanNet', 'Split\n修复后']
    downstream = []
    for method in order:
        if method in ('knet', 'split'):
            values = [r['best_validation_600_rmse_m'] for r in summary if r['method'] == method]
        else:
            rows = [r for r in val if r['method'] == method]
            if any(r['failures'] or r['validation_rmse_m'] is None for r in rows):
                raise ValueError(f'Downstream validation failures: {method}; do not silently omit seeds')
            values = [r['validation_rmse_m'] for r in rows]
        downstream.append(dict(method=method, values=values, mean=float(np.mean(values)),
                               sd=float(np.std(values, ddof=1)), horizon_frames=600))
    fig, ax = plt.subplots(figsize=(10.8, 4.3), constrained_layout=True)
    for i, r in enumerate(downstream):
        color = '#9CA3AF' if i < 2 else '#0D9488' if i < 4 else '#0F4C81' if i < 6 else '#C84B31'
        ax.bar(i, r['mean'], width=.58, color=color, alpha=.82, zorder=2)
        if i >= 2:
            ax.errorbar(i, r['mean'], yerr=r['sd'], color='#374151', capsize=3, linewidth=.9, zorder=3)
            ax.scatter(i + np.linspace(-.14, .14, len(r['values'])), r['values'],
                       marker='o', s=22, facecolor='white', edgecolor='#374151', zorder=4)
        ax.text(i, max(r['values']) + .35, f"{r['mean']:.2f}", ha='center', fontsize=8.5)
    ax.axhline(downstream[0]['mean'], color='#6B7280', linestyle='--', linewidth=1)
    ax.set_xticks(range(len(order)), labels); ax.set_ylim(0, 19); grid(ax)
    ax.set_ylabel('验证位置 RMSE / m（每条前 600 帧）')
    ax.set_title('滤波闭环诊断 · 相同 8 条验证轨迹 · 神经方法均值 ± 种子标准差')
    fig.supxlabel('开发验证，尚非公平性冻结后的论文排名；子网络与端到端方法的选模规则不同', fontsize=8.5)
    save(fig, a.output, '04_downstream_validation_diagnostic')

    fields = ['run', 'method', 'seed', 'head', 'step', 'loss', 'validation_loss', 'validation_position_rmse_m', 'seconds']
    with (a.output / 'logged_curves.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n'); w.writeheader(); w.writerows(raw)
    result = dict(scope='development only; test not evaluated', fonts=fonts,
        official=summary, downstream_validation_600=downstream,
        source_sha256=SOURCES, logged_interval=100, smoothing='none',
        caveats=['Loss definitions differ; no cross-method loss ranking.',
        'A logged training loss is one minibatch, not an epoch average.',
        'Curriculum changes at 300/600/1000 updates alter the training problem.',
        'Original heads selected on teacher loss; official nets on position RMSE.',
        '600-frame diagnostic and 2500-frame Split validation must not be mixed.',
        'Training end is not proof of convergence.'])
    (a.output / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    text = '''# CV/CT 训练曲线审查（开发验证）

运行：`.venv/bin/python IMM-KalmanNet/experiments/development/exp1/plot_training.py`

- `01_official_loss_validation`：KalmanNet 与修复后的 Split。每种独立损失坐标，右栏统一用每条验证轨迹前 600 帧的位置 RMSE；星号为所选权重。
- `02_immkn_window10_heads`、`02_immkn_window1_heads`：原 IMM-KN 六个子网络的教师目标 MSE，实线训练、虚线验证。μ 网络均使用单帧输入。
- `03_split_repair_diagnostic`：保留旧错误损失造成的发散，× 为 NaN/Inf，不是缺失记录；修复前曲线不参与有效基线。
- `04_downstream_validation_diagnostic`：同样的 8 条验证轨迹、前 600 帧，展示子网络损失之外的实际滤波效果。误差棒仅为 3 个训练种子标准差，不代表轨迹置信区间；确定性方法仅一根固定柱。

## 如何判断是否重训

1. 旧位置损失训练的 Split 权重作废，不能恢复训练后当作干净复现。CV/CT 已从头修复重训三种子；旧 RML/MuJoCo 的 Split 尚需重训。
2. 当前 Split 三种子最佳点都在 1500 步预算末端，仍有下降趋势。可按相同验证规则延长训练核查，不等同于必须从头再训。
3. KalmanNet 已有中后期最优点，当前曲线有限且较稳定，暂无证据要求作废重训。
4. IMM-KN 教师目标 loss 下降并不保证滤波性能改善；当前完整窗口方案的下游误差高于标定 IMM。应先检查协方差预测和接入方式、教师目标与最终估计目标的一致性，避免只加轮数。

## 阅读限制

每 100 步仅记录一个训练批次 loss，未平滑，也不是 epoch 平均。序列长度在 300/600/1000 步后增大，阶段间 loss 波动不直接等于退化。不同模型 loss 定义和归一化不同，禁止直接比较绝对值。当前不含测试集成绩，选模协议尚未统一冻结。传统 IMM 没有神经训练 loss，因此只展示下游误差。

PNG 为 300 DPI，PDF 为矢量。Linux 缺少宋体/Times New Roman 时使用 Noto Serif CJK SC/Tinos；实际选择写在 summary.json。原始点、源文件校验和分别保存于 logged_curves.csv 和 summary.json。论文及原有结果图均未修改。
'''
    (a.output / 'README.md').write_text(text)
    print(json.dumps({'output': str(a.output), 'summary': summary, 'downstream': downstream}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
