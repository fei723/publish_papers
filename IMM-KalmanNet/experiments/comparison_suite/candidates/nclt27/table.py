"""Create a checked full-date comparison. Never pool test dates into frames."""
from pathlib import Path
import sys,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(root):
    out=root/'baselines'
    read=lambda p:json.loads(p.read_text())
    dates=read(root/'data/split.json')['test']
    names=['rmse','turn','missing','long_gap','yaw']
    seeds=[17,29,41];methods={}
    for m,label in [('Calibrated','Calibrated IMM-EKF'),('Adaptive','Adaptive IMM-EKF'),('Mismatch','Mismatched IMM-EKF'),('EKF','CTRA-EKF'),('DR','DR'),('Fixed','Fixed gain')]:
        methods[label]=[dict(step=None,dates={d:read(out/f'{m}_{d}.json') for d in dates})]
    for m,label in [('knet','KalmanNet'),('split','Split-KalmanNet')]:
        for tag,extra in [('test',''),('trained',' (step > 0)')]:
            records=[read(out/'paired'/f'{m}_{s}'/(tag+'.json')) for s in seeds]
            if tag=='test':
                for s,z in zip(seeds,records):
                    old=out/f'{m}_{s}'/'test.json'
                    if old.exists():np.testing.assert_allclose(z['mean'],read(old)['mean'],rtol=1e-4)
                    if z['step']==0:
                        for d in dates:np.testing.assert_allclose(z['dates'][d]['rmse'],methods['Fixed gain'][0]['dates'][d]['rmse'],atol=1e-4)
            methods[label+extra]=records
    saved=read(root/'run/test.json')
    methods['IMM-KN']=[saved['full_'+str(s)] for s in seeds]
    lines=['# NCLT 22/2/3 · 七维滤波对照','',
        '每个测试日从第 2 秒开始计分，先计算日内 RMSE，再对日期等权平均。三种子结果为均值 ± 样本标准差。选中步按 17、29、41 顺序列出。','',
        '|方法|选中步|位置 m|转弯 m|缺测 m|最长缺测 m|航向 °|','|---|---|---|---|---|---|---|']
    stats={}
    with (out/'metrics.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','seed','step','date']+names)
        for m,rows in methods.items():
            data=np.array([[[r['dates'][d][k] for k in names] for d in dates] for r in rows])
            assert np.isfinite(data).all()
            for i,r in enumerate(rows):
                for j,d in enumerate(dates):
                    w.writerow([m,seeds[i] if len(rows)>1 else '',r['step'],d,*data[i,j]])
            stats[m]=data.mean(1)
            val=[f'{v.mean():.3f}'+(f' ± {v.std(ddof=1):.3f}' if len(v)>1 else '') for v in stats[m].T]
            steps=' / '.join(str(r['step']) for r in rows) if len(rows)>1 else '—'
            lines.append('|'+'|'.join([m,steps,*val])+'|')
    lines+=['','第 0 步为固定位置增益 0.05，未产生学习收益。step > 0 为排除初值后按验证集选模的补充诊断。单模型神经方法为七维误差状态适配。缺测指自然 GPS 缺测。','',
            '|方法|'+'|'.join(dates)+'|','|---|---|---|---|']
    for m,rows in methods.items():
        lines.append('|'+m+'|'+'|'.join(f"{np.mean([r['dates'][d]['rmse'] for r in rows]):.3f}" for d in dates)+'|')
    text='\n'.join(lines)+'\n'
    (out/'summary.md').write_text(text)
    print(text)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(9,3.4),sharey=True,layout='constrained')
    display=[m for m in stats if m not in ('DR','KalmanNet','Split-KalmanNet')]
    for k,(ax,title) in enumerate(zip(axs,['Overall','Turning','GPS unavailable'])):
        for i,m in enumerate(display):
            v=stats[m][:,k]
            color='#0F4C81' if m=='IMM-KN' else '#0D8377' if 'Adaptive' in m else '#B45330' if 'step' in m else '#677383'
            ax.errorbar(v.mean(),i,xerr=v.std(ddof=1) if len(v)>1 else None,fmt='o' if len(v)>1 else 's',ms=5,capsize=3,color=color)
        ax.set_yticks(range(len(display)),[m.replace(' (step > 0)','*') for m in display])
        ax.grid(axis='x',ls='--',color='#D1D5DB',lw=.6);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Position RMSE (m)')
    axs[0].invert_yaxis()
    fig.supxlabel('* Best trained checkpoint excluding step 0. Error bars show one SD across three seeds.',fontsize=8)
    for ext in ['pdf','png']:fig.savefig(out/('comparison.'+ext),dpi=300,bbox_inches='tight')
if __name__=='__main__':report(Path(sys.argv[1]))
