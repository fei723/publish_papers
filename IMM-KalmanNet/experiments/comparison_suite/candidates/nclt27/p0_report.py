"""Audit and display frozen choices, including the original perturbation experiment."""
import sys,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(dest):
    read=lambda name:json.loads((dest/(name+'.json')).read_text())
    results,protocol,grid=map(read,('results','protocol','grid'))
    days=protocol['splits']['validation']+protocol['splits']['test']
    assert len(grid)==113 and all(set(v['dates'])==set(days[:2]) for v in grid)
    assert all(set(v['dates'])==set(days[2:]) for v in results.values())
    bykey={tuple(v['key']):v for v in grid}
    cols=['rmse','turn','missing','long_gap','yaw']
    with (dest/'per_date.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['configuration','model','Q_factor','GPS_R_factor','transition','initial_P','split','date',*cols])
        for name,v in results.items():
            for part,b in [('validation',bykey[tuple(v['key'])]),('test',v)]:
                for d,r in b['dates'].items():w.writerow([name,*v['key'],part,d,*[r[k] for k in cols]])
    lines=['# NCLT · 七维滤波先验标定','',
        '沿用 22/2/3 日期划分。Q 与 GPS R 的因子作用于协方差。主扫描固定初始位置协方差。经验转移矩阵由训练日期的工况代理估计。验证集按日等权位置 RMSE 选参，测试结果用于探索性分析。','',
        '|对照|Q 倍率|R 倍率|转移|验证 m|测试 m|转弯 m|缺测 m|最长缺测 m|航向 °|','|---|---|---|---|---|---|---|---|---|---|']
    for name,v in results.items():
        _,q,r,p,_=v['key']
        numbers=[v['validation']]+[v['mean'][k] for k in cols]
        lines.append(f'|{name}|{q:g}|{r:g}|{p}|'+ '|'.join(f'{n:.3f}' for n in numbers)+'|')
    lines+=['','original 为原配置。joint 为联合选参。Adaptive_shared 使用 IMM_joint 的先验。factor 为原失配实验的全因子拆分。old_mismatch 同时将初始位置协方差放大 10 倍。','',
            '|配置|'+'|'.join(days)+'|','|---|---|---|---|---|---|']
    for name,v in results.items():
        values={**bykey[tuple(v['key'])]['dates'],**v['dates']}
        lines.append('|'+name+'|'+'|'.join(f"{values[d]['rmse']:.3f}" for d in days)+'|')
    (dest/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:29]))
    fig,axes=plt.subplots(1,3,figsize=(9.6,3.4),layout='constrained',sharey=True)
    for ax,m in zip(axes,['EKF','IMM','Adaptive']):
        rows=[results[m+'_'+s] for s in ['original','joint']]
        idx=np.arange(3)
        for j,v in enumerate(rows):
            vals=[v['dates'][d]['rmse'] for d in days[2:]]
            ax.bar(idx+(j-.5)*.38,vals,.36,label=['Original','Validation-selected'][j],color=['#9CA3AF','#0F4C81'][j])
        ax.set_xticks(idx,[d[2:].replace('-','/') for d in days[2:]],fontsize=8)
        ax.set_title({'EKF':'CTRA-EKF','IMM':'IMM-EKF','Adaptive':'Adaptive IMM-EKF'}[m],fontsize=10)
        ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',ls='--',alpha=.3)
    axes[0].set_ylabel('Position RMSE (m)')
    axes[-1].legend(fontsize=8,frameon=False)
    for ext in ['png','pdf']:fig.savefig(dest/('dates.'+ext),dpi=300,bbox_inches='tight')
if __name__=='__main__':report(Path(sys.argv[1]))
