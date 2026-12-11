"""Archive a completed reimplementation with selected weights and result figures."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot import style,grid
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,default=HERE/'reports/paper_settings_seed17_20261211');a=p.parse_args()
    if not (a.run/'COMPLETE').exists():raise RuntimeError('Training incomplete')
    cases={'nominal':'test_n1000_pd1_rNone_aNone.json','ood':'ood_n1000_pd1_rNone_aNone.json','fixed_noise':'test_n1000_pd1.0_r50.0_a0.5.json','missing':'test_n1000_pd0.8_r50.0_a0.5.json'}
    results={k:json.loads((a.run/'evaluation'/v).read_text()) for k,v in cases.items()}
    a.output.mkdir(parents=True,exist_ok=False)
    for name in ['source.json','status.json','validation.json','loss_normalization.json']:shutil.copy2(a.run/name,a.output/name)
    for method in ['CV','CTmax','CTmin','plain','attention']:
        out=a.output/method;out.mkdir()
        for name in ['weights.pt','training.json','selected_validation.json']:
            if (a.run/method/name).exists():shutil.copy2(a.run/method/name,out/name)
    output_rows=[]
    for case,d in results.items():
        shutil.copy2(a.run/'evaluation'/cases[case],a.output/cases[case])
        for r in d['rows']:
            output_rows.append(dict(case=case,method=r['method'],position_rmse_m=r['mean_position_rmse_m'],velocity_rmse_mps=r['mean_velocity_rmse_mps'],mode_accuracy=r.get('mode_accuracy'),
                position_coordinate_rmse_m=r['mean_position_coordinate_rmse_m'],velocity_coordinate_rmse_mps=r['mean_velocity_coordinate_rmse_mps']))
    with (a.output/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output_rows[0]),lineterminator='\n');w.writeheader();w.writerows(output_rows)
    style();names=['Nominal_IMM','AvgKalmanNets','EnsKNets','AttEnsKNets'];labels=['IMM','等权集成','EnsKNets','AttEnsKNets'];colors=['#9CA3AF','#0D9488','#0F4C81','#C84B31']
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.8),constrained_layout=True)
    for row,case in enumerate(['nominal','ood']):
        for col,(key,ylabel) in enumerate([('per_trajectory_position_rmse_m','位置 RMSE / m'),('per_trajectory_velocity_rmse_mps','速度 RMSE / (m/s)')]):
            ax=axes[row,col]
            for j,(name,color) in enumerate(zip(names,colors)):
                r=next(r for r in results[case]['rows'] if r['method']==name);v=np.asarray(r[key])
                violin=ax.violinplot(v,positions=[j],widths=.65,showextrema=False)
                for body in violin['bodies']:body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.3)
                ax.boxplot(v,positions=[j],widths=.15,showfliers=False,medianprops=dict(color=color),whiskerprops=dict(color=color),capprops=dict(color=color))
                ax.scatter(j,v.mean(),marker='D',s=25,color=color,zorder=4)
            ax.set_xticks(range(4),labels);ax.set_ylabel(ylabel);ax.set_title(('常规独立测试' if case=='nominal' else 'OOD 独立测试')+' · 1000 条轨迹');grid(ax)
    fig.suptitle('论文结构重实现 · 自行生成数据 · seed17（不代表作者原始测试成绩）',fontsize=10.5)
    for ext in ['png','pdf']:fig.savefig(a.output/f'rmse_distributions.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    table='\n'.join(f"| {r['method']} | {r['position_rmse_m']:.2f} | {r['velocity_rmse_mps']:.2f} | {100*r['mode_accuracy']:.2f}% |" if r['mode_accuracy'] is not None else f"| {r['method']} | {r['position_rmse_m']:.2f} | {r['velocity_rmse_mps']:.2f} | — |" for r in output_rows if r['case']=='nominal')
    (a.output/'README.md').write_text(f'''# EnsKNets / AttEnsKNets 完成记录

三个专家各10epoch，两个集成各500epoch；50000条训练、5000条验证，种子17。训练完成后执行1000条常规测试、1000条OOD测试及相同固定传感器噪声下Pd=1/Pd=0.8配对评估，无训练失败。选择按验证loss，未根据测试更换权重。

本次为按公开描述独立重实现，数据自行生成；作者源码/原始数据未取得，注意力正号、IN轴等假设见父级README。不能宣称已复现原表数值或其注意力优势，也不能与原CVCT 20/8开发基准的10m误差直接对比。

## 常规测试（二维欧氏RMSE）

| 方法 | 位置 / m | 速度 / (m/s) | 模式准确率 |
|---|---:|---:|---:|
{table}

普通EnsKNets在当前重实现的四组评估中位置和速度误差均低于注意力版；注意力版模式准确率较高，分类更准并不自动等于状态误差更低。打印式Softmax(+NIS)的歧义仍保留，未用测试结果调整其符号。

论文原表可能采用按坐标平均RMS。本目录同时保存每坐标RMS，二维欧氏RMSE是其√2倍；使用不同定义不能声称复现误差不一致。

保存选定专家与集成权重、全部训练历史、来源配置、原始逐轨迹评估JSON、汇总CSV、PNG300DPI和PDF分布图。仅一个训练种子，图中分布为不同独立轨迹，不是多训练种子置信区间。完整数据与缓存留在原run目录，没有上传大缓存。
''')
    hashes={str(p.relative_to(a.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.rglob('*') if p.is_file()}
    (a.output/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(table)


if __name__=='__main__':main()
