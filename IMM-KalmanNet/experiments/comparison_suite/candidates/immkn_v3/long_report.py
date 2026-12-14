"""Summarize independent seed selection without treating zero-step as learned."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .long_train import SEEDS,stopped

def read(p):
    return json.loads(p.read_text())

def display(a):
    return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'

def main(root):
    lines=['# IMM-KN v3 连续训练长度对照','',
        '等权汇总每条轨迹或每个测试日的位置 RMSE，单位为 m。网络结果为 17、29、41 三个种子均值 ± 样本标准差。第 0 步是解析 Adaptive IMM。主结果允许选中第 0 步。排除第 0 步的已训练结果仅作诊断。','',
        '|任务|连续长度|停止步|选择步|解析初始|验证选择后|仅已训练权重|',
        '|---|---|---|---|---|---|---|']
    fig,axes=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
    details=[];scores=[];traces=[]
    for ax,bank in zip(axes,['cvct','nclt']):
        for short,color in [(True,'#0F4C81'),(False,'#C84B31')]:
            top=(root/'short' if short else root)/bank
            seed_rows=[]
            for sid in SEEDS:
                s=str(sid)
                d=top/s if bank=='cvct' else top
                protocol=read(d/'protocol.json')
                length=protocol['length']
                v=read(d/'validation.json')
                choice=v['chosen'][s]
                records={int(k):r for k,r in v['scores'][s].items()}
                stop=v['stop'][s]
                assert min(records,key=lambda k:records[k]['mean']['rmse'])==choice
                assert stop==max(records) and (stop==1000 or stopped(records))
                test=read(d/'test.json');fit=read(d/'after_fit.json')[s]
                if choice==0:assert test[s]==test['zero']
                for mode,obj in [('selected',test[s]),('trained',fit),('initial',test['zero'])]:
                    for k,metrics in obj['records'].items():
                        for name,val in metrics.items():scores.append([bank,length,s,mode,k,name,val])
                seed_rows.append((stop,choice,test['zero']['mean']['rmse'],test[s]['mean']['rmse'],fit['mean']['rmse']))
                details.append([bank,length,s,stop,choice,v['trained'][s],records[choice]['mean']['rmse'],test[s]['mean']['rmse'],fit['mean']['rmse']])
                for step,r in records.items():
                    traces.append((bank,length,s,step,r['mean']['rmse']))
                ax.plot(list(records),[r['mean']['rmse'] for r in records.values()],lw=1.25,
                        color=color,marker={17:'o',29:'s',41:'^'}[sid],markersize=3,
                        label=str(length) if sid==17 else None)
            stop,chosen,base,main,fit=zip(*seed_rows)
            strings=['/'.join(map(str,a)) for a in (stop,chosen)]
            lines.append('|'+ '|'.join([bank,str(length),*strings,f'{base[0]:.4f}',display(main),display(fit)])+'|')
        ax.set_title('CV/CT' if bank=='cvct' else 'NCLT')
        ax.legend(title='Frames' if bank=='cvct' else 'Seconds',frameon=False,fontsize=8)
        ax.grid(axis='y',ls='--',alpha=.35)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xlabel('Optimizer steps');ax.set_ylabel('Validation RMSE (m)')
    lines+=['','CV/CT 每段预测 62 帧，NCLT 每段预测 16 秒。两组都使用最近四个分段的位置误差均值惩罚，同一窗口内仅在开头预热。所有日期和轨迹均独立评估。CV/CT 验证沿用每条前 600 帧，测试使用完整 2500 帧。开发中多次评估过这些测试记录，本对照不属于独立盲测。']
    for file,header,rows in [('summary.csv','task length seed stop chosen chosen_nonzero val_rmse test_rmse trained_rmse',details),
                             ('metrics.csv','task length seed policy record metric value',scores),
                             ('validation.csv','task length seed step val_rmse',traces)]:
        with (root/file).open('w') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    for ext in ('pdf','png'):fig.savefig(root/('validation.'+ext),bbox_inches='tight',dpi=300)
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main(Path(sys.argv[1]))
