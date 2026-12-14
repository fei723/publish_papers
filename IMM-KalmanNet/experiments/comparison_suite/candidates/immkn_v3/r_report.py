"""Validation and test summaries for the frozen R branch sensitivity study."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .r_study import VARIANTS,SEEDS,read

def main(source,out):
    rows=[json.loads(line) for line in (out/'scores.jsonl').read_text().splitlines()]
    plan=read(out/'plan.json')
    assert sorted([v['task'],v['seed'],v['step'],v['phase'],v['record']] for v in rows)==sorted(plan['jobs'])
    def chosen(row):
        path=source/row['task']
        if row['task']=='cvct':path/=str(row['seed'])
        return row['step']==read(path/'validation.json')['trained'][str(row['seed'])]
    paired=[r for r in rows if chosen(r)]
    def score(task,phase,mode,k='rmse',day=None):
        return np.array([np.mean([row['values'][mode][k] for row in paired if row['task']==task and row['phase']==phase
                    and row['seed']==s and (day is None or row['record']==day)]) for s in SEEDS])
    lines=['# IMM-KN v3 观测协方差残差诊断','',
        '使用原 256/32 训练中按验证集选出的最佳非零权重。各设置共享同一检查点，不重训。NCLT 原协议允许第 0 步，三个种子均回退到解析初值，因此这里的成绩只作敏感性分析。误差单位为 m，按记录等权平均后再按种子统计。','',
        '|R 修正|NCLT 验证|NCLT 测试|测试有观测|测试缺测|测试转弯|CV/CT 验证|CV/CT 测试|切换段|',
        '|---|---|---|---|---|---|---|---|---|']
    for mode in VARIANTS:
        nums=[]
        for task,ks in [('nclt',['rmse','present','missing','turn']),('cvct',['rmse','switch'])]:
            nums.append(f"{score(task,'validation',mode).mean():.4f}")
            for k in ks:
                a=score(task,'test',mode,k)
                nums.append(f'{a.mean():.4f} ± {a.std(ddof=1):.4f}' if k=='rmse' else f'{a.mean():.4f}')
        lines.append('|'+mode+'|'+'|'.join(nums)+'|')
    lines+=['','原版方差倍率为 exp(tanh(a))。floor80 在 0.8 截断下调，up_only 只允许放大。off 将倍率置为 1，仍保留解析协方差匹配与鲁棒门控。guard 为事后探索，依据修正前的混合新息马氏距离，超过 2.5 时只允许放大。','',
            '|NCLT 日期|分组|原版|最低 0.8|只上调|关闭|条件保护|','|---|---|---|---|---|---|---|']
    for phase in ('validation','test'):
        for day in sorted(set(r['record'] for r in paired if r['task']=='nclt' and r['phase']==phase)):
            lines.append('|'+day+'|'+phase+'|'+'|'.join(f"{score('nclt',phase,mode,day=day).mean():.4f}" for mode in VARIANTS)+'|')
    with (out/'scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['task','seed','step','phase','record','paired','mode','metric','value'])
        for r in rows:
            for mode,values in r['values'].items():
                for k,v in values.items():w.writerow([r[x] for x in ('task','seed','step','phase','record')]+[chosen(r),mode,k,v])
    day='2013-02-23'
    data=[]
    for r in paired:
        if r['record']==day:
            with np.load(out/f"nclt_{r['seed']}_{r['step']}_{day}.npz") as v:
                data.append((v['error'],v['factors'].mean(-1),v['valid'],v['guard'],r['seed']))
    errors=np.stack([x[0] for x in data])
    scale=np.stack([x[1] for x in data])
    valid=data[0][2]
    time=np.arange(len(valid))+2
    win=(time>=2144)&(time<2204)
    lines+=['','原先定位的 2013-02-23 验证日第 2144 至 2204 秒区间，按种子与时间合并计算 RMSE。倍率为鲁棒门控前的 R 对角元平均倍率。','',
        '|设置|区间 RMSE|区间平均倍率|区间下调占比（两轴均值）|','|---|---|---|---|']
    fig,axes=plt.subplots(2,1,figsize=(7.4,4.6),sharex=True,layout='constrained')
    for i,(name,c,ls) in enumerate(zip(['Original','Floor 0.8','Increase only','Off','Guard'],['#C84B31','#0F4C81','#0D9488','#4B5563','#733DA5'],['-',':','-','--','-.'])):
        a=scale[:,i,win&valid]
        lines.append(f'|{VARIANTS[i]}|{np.sqrt(np.mean(errors[:,i,win]**2)):.3f}|{a.mean():.3f}|{(a<1).mean():.1%}|')
        axes[0].plot(time,errors[:,i].mean(0),ls=ls,lw=1.55,color=c,label=name)
        axes[1].plot(time,np.where(valid,scale[:,i].mean(0),np.nan),ls=ls,lw=1.35,color=c)
    counts='、'.join(f"种子 {x[4]} 触发 {x[3][win].sum()} 次" for x in sorted(data,key=lambda x:x[4]))
    lines+=['',f'窗口内有效 GPS 观测 {valid[win].sum()} / {win.sum()}。条件保护分支中，{counts}。窗口前的修正会通过递推影响窗口内的估计。图中曲线为三种子逐时刻均值，阴影为统计区间。']
    for ax in axes:
        ax.set_xlim(2044,2304);ax.axvspan(2144,2204,color='#FEF3C7',alpha=.6,zorder=0)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',ls='--',alpha=.25)
        ax.relim();ax.autoscale_view(scalex=False)
    axes[0].legend(ncol=5,frameon=False,fontsize=9,loc='lower center',bbox_to_anchor=(.5,1))
    axes[0].set_ylabel('Position error (m)');axes[1].set_ylabel('R multiplier')
    axes[1].set_xlabel('Elapsed time (s)')
    for ext in ['png','pdf']:fig.savefig(out/('event.'+ext),dpi=300,bbox_inches='tight')
    text='\n'.join(lines)+'\n';(out/'summary.md').write_text(text);print(text)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
