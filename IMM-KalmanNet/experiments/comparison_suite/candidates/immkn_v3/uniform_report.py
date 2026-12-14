"""Report the common 256/32 protocol together with the earlier short controls."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .long_train import SEEDS,stopped

def read(file):
    return json.loads(file.read_text())

def fmt(vals):
    return f'{np.mean(vals):.4f} ± {np.std(vals,ddof=1):.4f}'

def report(root,previous):
    entries=[];curves=[];records=[]
    lines=['# IMM-KN v3 · 256 步连续递推，32 步截断反传','',
           '按 17、29、41 三个种子汇总，误差单位为 m。初值为 Adaptive IMM 或 Adaptive IMM-EKF。第 0 步回退表示未选中学习权重。非零列仅诊断。','',
           '|任务|连续 / 截断|停止步|选中步|解析初值|测试位置 RMSE|仅非零权重|',
           '|---|---|---|---|---|---|---|']
    fig,axs=plt.subplots(1,2,figsize=(9.0,3.7),layout='constrained')
    for ax,bank in zip(axs,['cvct','nclt']):
        for folder,col in [(previous/'short','#C84B31'),(root,'#0F4C81')]:
            rows=[]
            for sid,mrk in zip(SEEDS,['o','s','^']):
                s=str(sid)
                path=folder/bank/s if bank=='cvct' else folder/bank
                cfg=read(path/'protocol.json')
                label=f"{cfg['length']} / {cfg['truncation']}"
                if folder==root:assert label=='256 / 32'
                v=read(path/'validation.json')
                hist={int(k):z for k,z in v['scores'][s].items()}
                chosen=v['chosen'][s];stop=v['stop'][s]
                assert min(hist,key=lambda j:hist[j]['mean']['rmse'])==chosen
                assert max(hist)==stop and (stop==1000 or stopped(hist))
                main=read(path/'test.json')
                fit=read(path/'after_fit.json')[s]
                assert main[s]==main['zero'] if not chosen else main[s]['mean']==fit['mean']
                for step,z in hist.items():
                    for day,r in z['records'].items():curves.append([bank,label,s,step,day,r['rmse']])
                for group,item in [('zero',main['zero']),('selected',main[s]),('trained',fit)]:
                    for day,r in item['records'].items():
                        for metric,value in r.items():records.append([bank,label,s,group,day,metric,value])
                row=(stop,chosen,main['zero']['mean']['rmse'],main[s]['mean']['rmse'],fit['mean']['rmse'])
                rows.append(row)
                entries.append([bank,label,s,*row,fit['step'],hist[chosen]['mean']['rmse']])
                ax.plot(list(hist),[z['mean']['rmse'] for z in hist.values()],lw=1.2,marker=mrk,color=col,ms=3,label=label if sid==17 else None)
            stops,selected,base,results,trained=zip(*rows)
            lines.append('|'+ '|'.join([bank,label,','.join(map(str,stops)),','.join(map(str,selected)),f'{base[0]:.4f}',fmt(results),fmt(trained)])+'|')
        ax.set_title('NCLT' if bank=='nclt' else 'CV/CT')
        ax.set_xlabel('Optimizer steps');ax.set_ylabel('Validation RMSE (m)')
        ax.legend(frameon=False,fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',ls='--',alpha=.3)
    lines+=['','两组训练连续长度和截断长度同时变化，无法将差异归于单一因素。训练损失跨四段计入位置偏差，本轮最长 128 步。CV/CT 仍以每条前 600 帧验证，NCLT 仍按两个整日等权选模。此前开发中已查看过测试记录，结果为探索性对照。','',
            '## NCLT 验证日诊断','',
            '固定第 100 步，推理时逐个关闭修正分支。三个种子等权平均，不参与选模。','',
            '|日期|配置|整体 m|有观测 m|缺测 m|','|---|---|---|---|---|']
    with (root/'nclt/validation_audit.csv').open() as f:aud=list(csv.DictReader(f))
    history=read(root/'nclt/validation.json')['scores']
    for date in sorted(set(r['date'] for r in aud)):
        for mask in ['initial','full','no_Q','no_R','no_Pi']:
            data=[r for r in aud if r['date']==date and r['mask']==mask]
            if mask=='full':
                for row in data:np.testing.assert_allclose(float(row['rmse']),history[row['seed']]['100']['records'][date]['rmse'])
            vals=[np.mean([float(r[k]) for r in data]) for k in ['rmse','gps_present','gps_missing']]
            lines.append('|'+ '|'.join([date,mask,*[f'{v:.4f}' for v in vals]])+'|')
    for fname,title,data in [('summary.csv','task horizon seed stop selected initial test nonzero_test nonzero_step validation',entries),('validation.csv','task horizon seed step date rmse',curves),('metrics.csv','task horizon seed policy date metric value',records)]:
        with (root/fname).open('w') as f:
            w=csv.writer(f);w.writerow(title.split());w.writerows(data)
    for ext in ('pdf','png'):fig.savefig(root/('validation.'+ext),dpi=300,bbox_inches='tight')
    text='\n'.join(lines)+'\n'
    (root/'summary.md').write_text(text)
    print(text)
if __name__=='__main__':report(*map(Path,sys.argv[1:]))
