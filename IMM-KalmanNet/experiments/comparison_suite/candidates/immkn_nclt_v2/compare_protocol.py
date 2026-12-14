"""Report NCLT methods and their different supervision from saved evaluations."""
import argparse
import json
from pathlib import Path
import statistics

CONDITIONS = ('gps', 'gps_outage10', 'gps_outage20', 'gps_outage30', 'rtk_sensitivity')
SEEDS = (17, 29, 41)


def result(paths, condition):
    values = []
    failed = 0
    for path in paths:
        file = path / condition / 'evaluation.json'
        if file.exists():
            data = json.loads(file.read_text())
            values.append(data['mean_date_rmse_m'])
            failed += data['failed']
    if len(values) != len(paths) or any(x is None for x in values):
        return f'待齐或失败 ({len(values)}/{len(paths)}, 失败日期 {failed})'
    mean = statistics.mean(values)
    return f'{mean:.3f} ± {statistics.stdev(values):.3f}' if len(values) > 1 else f'{mean:.3f}'


def report(baseline, retry, teacher, output):
    methods = {
        'Calibrated IMM': [baseline/'classical/calibrated'],
        'Adaptive IMM': [baseline/'classical/adaptive'],
        'Mismatched IMM': [baseline/'classical/mismatch'],
        'KalmanNet': [baseline/f'knet_seed{s}' for s in SEEDS],
        'Split-KalmanNet': [baseline/f'split_seed{s}' for s in SEEDS],
        'IMM-KN v2，仅蒸馏': [retry/f'immkn_seed{s}/distill_only' for s in SEEDS],
        'IMM-KN v2，蒸馏＋微调': [retry/f'immkn_seed{s}/distill_finetuned' for s in SEEDS],
        'KalmanNet，教师预训练＋微调': [teacher/f'knet_seed{s}/finetune' for s in SEEDS],
        'Split-KalmanNet，教师预训练＋微调': [teacher/f'split_seed{s}/finetune' for s in SEEDS],
    }
    lines = [
        '# NCLT 对比结果与信息可见性', '',
        '全部方法使用同一日期划分、GPS 观测及缺测掩码、轮速和 IMU 航向、起始观测及参考轨迹。'
        'RMSE 为各测试日期等权平均。神经方法汇报三个训练种子的均值与标准差。', '',
        '| 方法 | 可见训练信息与调参方式 |',
        '|---|---|',
        '| 三种传统 IMM | 用训练日期的参考与传感器估计 Q/R；转移矩阵与 Adaptive 更新规则固定；失配参数预设 |',
        '| KalmanNet / Split-KalmanNet | 用训练参考位置监督，以两条完整验证日期选模，单一名义运动假设 |',
        '| IMM-KN v2 | 先用训练数据标定的解析 IMM 内部量蒸馏，然后用训练参考位置微调，以两个完整验证日期选模 |',
        '| 教师预训练对照 | 同一解析 IMM、同一批 256 帧教师片段，监督融合位置输出；之后采用相同位置损失、采样和验证规则 |', '',
        '教师来源相同，但 v2 的内部量目标和两个对照的输出目标不同。蒸馏预算与模型计算量也不同。'
        '已有测试日期用于探索性分析，正式泛化结论需独立验证。', '',
        '| 方法 | GPS | 缺测 10 s | 缺测 20 s | 缺测 30 s | RTK |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for m, paths in methods.items():
        lines.append('| ' + ' | '.join([m] + [result(paths, c) for c in CONDITIONS]) + ' |')
    lines.extend(['', '## IMM-KN v2 验证集进度', ''])
    for seed in SEEDS:
        f = retry/f'immkn_seed{seed}/training.json'
        if f.exists():
            values = json.loads(f.read_text())
            finite = [v for v in values if v['validation_rmse_m'] is not None]
            if finite:
                best = min(finite, key=lambda v:v['validation_rmse_m'])
                lines.append(f'- Seed {seed} 完整验证至第 {values[-1]["step"]} 步，最佳为第 {best["step"]} 步，RMSE {best["validation_rmse_m"]:.3f} m。')
    output.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for option in ('baseline','retry','teacher','output'):
        p.add_argument('--'+option,type=Path,required=True)
    a=p.parse_args()
    report(a.baseline,a.retry,a.teacher,a.output)
