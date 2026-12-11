"""Render the completed all-method validation snapshot, keeping seed counts explicit."""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot import style,grid
HERE=Path(__file__).resolve().parent
NAMES={'Calibrated_IMM':'标定 IMM','Adaptive_IMM':'自适应 IMM','Mismatched_IMM':'失配 IMM',
 'KalmanNet':'KalmanNet','Split_KalmanNet':'Split（修复后）','Full_window10':'原 IMM-KN（窗口10）',
 'Full_frame1':'原 IMM-KN（单帧）','Mixing_only':'原方案：Mixing-only','Cov_only':'原方案：Cov-only',
 'Structured_joint':'新版：联合学习','Structured_noise':'新版：仅学 Q/R','Structured_transition':'新版：仅学转移先验'}
ORDER=['Calibrated_IMM','Adaptive_IMM','Mismatched_IMM','KalmanNet','Split_KalmanNet','Full_window10','Full_frame1','Mixing_only','Cov_only','Structured_joint','Structured_noise','Structured_transition']


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=HERE/'reports/all_method_validation_20261211');a=p.parse_args();root=a.input
    if not (root/'COMPLETE').exists():raise RuntimeError('Comparison still running; do not label a partial snapshot complete')
    source=json.loads((root/'summary.json').read_text());group=defaultdict(list)
    for row in source['rows']:group[row['method']].append(row)
    selected={m:next((r for r in group[m] if r['seed'] in [17,None]),None) for m in ORDER}
    if any(r is None for r in selected.values()):raise ValueError('Seed17 comparison is incomplete')
    table='\n'.join(f"| {NAMES[m]} | {selected[m]['mean_rmse_600_m']:.3f} | {selected[m]['mean_rmse_2500_m']:.3f} |" for m in ORDER)
    stats=[]
    for method in ORDER:
        rows=group[method];seeds=[r['seed'] for r in rows if r['seed'] is not None]
        stat=dict(method=method,name=NAMES[method],completed_training_seeds=seeds)
        for length in [600,2500]:
            values=[r[f'mean_rmse_{length}_m'] for r in rows]
            stat[f'mean_{length}_m']=float(np.mean(values));stat[f'seed_sd_{length}_m']=float(np.std(values,ddof=1)) if len(seeds)>1 else None
        stats.append(stat)
    style();fig,axes=plt.subplots(1,2,figsize=(11.1,6),sharey=True,constrained_layout=True)
    for ax,length,title in zip(axes,[600,2500],['验证前 600 帧','完整 2500 帧验证']):
        values=[selected[m][f'mean_rmse_{length}_m'] for m in ORDER]
        for i,(m,v) in enumerate(zip(ORDER,values)):
            color='#0F4C81' if m.startswith('Structured') else '#0D9488' if m in ['KalmanNet','Split_KalmanNet'] else '#C84B31' if m in ['Full_window10','Full_frame1','Cov_only'] else '#9CA3AF'
            ax.barh(i,v,color=color,height=.62,alpha=.87)
            ax.text(v+.13,i,f'{v:.3f}',va='center',fontsize=8)
        ax.axvline(selected['Calibrated_IMM'][f'mean_rmse_{length}_m'],color='#6B7280',linestyle='--',linewidth=.9)
        ax.set_xlim(0,max(values)*1.15);ax.set_xlabel('平均位置 RMSE / m');ax.set_title(title);grid(ax)
    axes[0].set_yticks(range(len(ORDER)),[NAMES[m] for m in ORDER]);axes[0].invert_yaxis()
    fig.suptitle('相同验证数据的全部方法对照 · 神经方法统一展示 seed17\n预算与选模准则尚未完全对齐，不作为正式测试排名',fontsize=10.5)
    for ext in ['png','pdf']:fig.savefig(root/f'all_methods_seed17.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    with (root/'README.md').open('w') as f:
        f.write(f'''# 全方法验证快照（CV/CT）

相同8条验证轨迹、排除最初两帧，单位m；先分别计算每条轨迹RMSE，再取平均。前600帧用于开发选模，完整2500帧用于检查完整递推。不重新选择完整序列上的最佳权重，不接触50条测试轨迹。

## 同一训练种子17的完整对照

传统方法无神经训练种子；神经方法统一seed17，避免新方法只有一个完成种子时与旧方法三种子均值混为一谈。

| 方法 | 前600帧 RMSE / m | 完整2500帧 RMSE / m |
|---|---:|---:|
{table}

## 边界

- KalmanNet、修复后Split训练1500次更新，新候选600次，原IMM-KN各头1200次；训练目标、预算及选模规则不同，尚不是正式公平性冻结后的测试排名。
- 原方案Mixing-only、Cov-only、窗口10与单帧均来自此前内部目标头的所选权重，没有重新训练。它们的前600帧与原逐轨迹结果校验，允许误差<0.001m。
- KalmanNet采用CPU FP32逐轨迹完整回放，并核对前600帧与原GPU选模误差。Split直接使用修复后已归档的全序列验证，不纳入错误位置监督的旧Split权重。
- 新版只纳入COMPLETE与VALIDATED同时存在的任务；仍在训练的种子不参与最终均值，快照可能落后于后台进度。种子数和均值/标准差见seed_summary.json。
- 标定、自适应IMM使用原冻结Spec；失配IMM使用与原benchmark相同的扰动族：Q/R各缩放10^[−1,1]、转移行Dirichlet(1)，每条验证轨迹固定一组，验证扰动种子331000+i。此项不是训练随机性或测试扰动抽样。
- 原始逐轨迹数值、权重与缓存SHA在JSON中；PNG 300DPI、PDF为矢量。论文及测试集均未修改。

复现：仓库根目录运行compare_validation.py，再运行report_validation_comparison.py。已完成的基础方法JSON被缓存复用，新版完成任务列表在每次汇总时重新读取。需要重新评估旧方法时应使用新的--output目录，避免混合数值实现版本。
''')
    (root/'seed_summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'compare_validation.py',Path(__file__).resolve()]}
    (root/'source_sha256.json').write_text(json.dumps(scripts,indent=2)+'\n')
    manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and p.name!='SHA256.json'}
    (root/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n');print(table)


if __name__=='__main__':main()
