from pathlib import Path
import json,sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(root):
    seeds=['17','29','41']
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.4),layout='constrained')
    lines=['# IMM-KN v3 · 平面差分试验','',
      '以零残差解析自适应滤波为对照。测试集按记录等权平均位置 RMSE。三个训练种子报告均值和样本标准差。选中 0 表示回退，不能计作学习收益。','']
    table=[]
    for ax,task in zip(axes,['cvct','nclt']):
        val=json.loads((root/task/'validation.json').read_text())
        test=json.loads((root/task/'test.json').read_text())
        base=test['zero']['mean']
        assert len(test['zero']['records'])==(3 if task=='nclt' else 1)
        lines+=['## '+task.upper(),'','|种子|选择步数|验证位置 m|测试位置 m|','|---|---|---|---|']
        for seed,color in zip(seeds,['#0F4C81','#0D9488','#C84B31']):
            it=val['chosen'][seed]
            v=val['scores'][seed]
            assert it==int(min(v,key=lambda k:v[k]['mean']['rmse']))
            ax.plot([int(k) for k in v],[row['mean']['rmse'] for row in v.values()],color=color,label=seed,marker='o',ms=4)
            lines.append(f"|{seed}|{it}|{v[str(it)]['mean']['rmse']:.4f}|{test[seed]['mean']['rmse']:.4f}|")
        if task=='cvct' and (root/'continuous/cvct/test.json').exists():
            folder=root/'continuous/cvct'
            c=json.loads((folder/'validation.json').read_text())
            ct=json.loads((folder/'test.json').read_text())
            curves=np.array([[r['mean']['rmse'] for r in c['scores'][seed].values()] for seed in seeds])
            ax.plot([int(k) for k in v],curves.mean(0),'k--',marker='x',label='Long mean')
            lines+=['','连续窗口对照（同为 200 步）','',
                    '|种子|选中步|测试 m|切换 m|模式准确率|','|---|---|---|---|---|']
            for seed in seeds:
                r=ct[seed]['mean']
                lines.append(f"|{seed}|{c['chosen'][seed]}|{r['rmse']:.5f}|{r['switch']:.5f}|{r['accuracy']:.5f}|")
                for k,value in r.items():table.append(['cvct_continuous',seed,'test',k,value])
            if (root/'cvct/no_q.json').exists():
                no_q=json.loads((root/'cvct/no_q.json').read_text())
                avg=np.mean([r['rmse'] for r in no_q.values()])
                lines+=['',f'短窗口第 100 步冻结权重关闭 Q 修正的测试均值为 {avg:.5f} m，仅为事后诊断。']
            lines+=['','短窗口主试验']
        ax.set_xticks([int(k) for k in v])
        ax.set_title('CV/CT' if task=='cvct' else 'NCLT')
        ax.set_xlabel('Training step');ax.set_ylabel('Validation RMSE (m)')
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.3,ls='--')
        ax.legend(title='Seed',frameon=False,fontsize=8)
        lines+=['','|指标|解析初值|验证选择后|','|---|---|---|']
        for k,b in base.items():
            a=np.array([test[s]['mean'][k] for s in seeds])
            lines.append(f'|{k}|{b:.5f}|{a.mean():.5f} ± {a.std(ddof=1):.5f}|')
        for s,row in test.items():
            for d,result in row['records'].items():
                for k,v in result.items():table.append([task,s,d,k,v])
        if task=='nclt':
            lines+=['','|测试日|解析初值|验证选择后|','|---|---|---|']
            for d,r in test['zero']['records'].items():
                avg=np.mean([test[s]['records'][d]['rmse'] for s in seeds])
                lines.append(f"|{d}|{r['rmse']:.4f}|{avg:.4f}|")
            if (root/'nclt/after_fit.json').exists():
                fitted=json.loads((root/'nclt/after_fit.json').read_text())
                lines+=['','排除第 0 步的补充诊断，仅按验证集选择已训练权重。','',
                        '|种子|步数|位置 m|转弯 m|缺测 m|','|---|---|---|---|---|']
                for seed,item in fitted.items():
                    r=item['mean']
                    lines.append(f"|{seed}|{item['step']}|{r['rmse']:.5f}|{r['turn']:.5f}|{r['missing']:.5f}|")
                    for d,v in item['records'].items():
                        for k,a in v.items():table.append(['nclt_after_fit',seed,d,k,a])
        lines.append('')
    for ext in ['png','pdf']:fig.savefig(root/('validation.'+ext),dpi=300,bbox_inches='tight')
    with (root/'metrics.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['task','seed','record','metric','value']);w.writerows(table)
    summary='\n'.join(lines)
    (root/'summary.md').write_text(summary)
    print(summary)
if __name__=='__main__':report(Path(sys.argv[1]))
