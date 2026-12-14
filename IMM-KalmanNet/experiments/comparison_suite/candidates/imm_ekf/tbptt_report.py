"""Build paired budget comparisons. Test results never enter model selection."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .neural_report import metrics

NAMES={'reset':'匹配片段，重置','paired':'匹配片段，连续','natural':'自然缺测','outage':'附加遮挡','score':'新息损失','joint':'遮挡＋新息','gyro':'仅陀螺仪 R','gps':'仅 GPS R','pi':'仅转移矩阵'}
SEEDS=[17,29,41]
def report(src,root):
    test=np.load(src/'test.npz')
    ref=metrics(test,np.load(src/'imm_avg_track.npz'))
    lines=['# NCLT 连续训练与更新预算验证','',
        '同一测试日，位置 RMSE 单位 m。步数依种子 17、29、41 排列。第 0 步为原始解析 IMM-EKF。240 步列使用截至第 240 步的验证最优检查点。延长列用最终验证最优检查点。表内所有测试结果均在停止训练后计算。','',
        '|配置|实际训练步数|240 步内选中|最终选中|240 步 RMSE|延长 RMSE|缺测|转弯|最长缺测|CT 精确率|CT 召回率|',
        '|---|---|---|---|---|---|---|---|---|---|---|',
        f"|解析 IMM-EKF|—|—|—|{ref['rmse']:.3f}|{ref['rmse']:.3f}|{ref['missing']:.3f}|{ref['turn']:.3f}|{ref['long_gap']:.3f}|{ref['precision']:.1%}|{ref['recall']:.1%}|"]
    detail=[];curves=[];hist={}
    for name,label in NAMES.items():
        runs=[]
        for seed in SEEDS:
            folder=root/f'{name}_{seed}'
            row=json.loads((folder/'result.json').read_text())
            runs.append(row)
            h=json.loads((folder/'history.json').read_text())
            hist[name,seed]=h
            assert h[-1]['step']==row['steps'] and row['steps']>=300
            for item in h:
                curves.append(dict(mode=name,seed=seed,step=item['step'],**item['validation']))
            for key,stepkey in [('at240','selected240'),('best','selected')]:
                best=min([v for v in h if key=='best' or v['step']<=240],key=lambda r:r['validation']['rmse'])
                assert row[stepkey]==best['step']
                file=folder/(key+'.npz')
                if not file.exists():
                    assert row['selected240']==row['selected']
                    file=folder/'best.npz'
                with np.load(file) as saved:
                    vals=metrics(test,saved)
                    np.testing.assert_allclose(saved['pi'].sum(-1),1.,atol=1e-10)
                    assert np.all(saved['factors']>0)
                for k,v in vals.items():np.testing.assert_allclose(row[key][k],v)
                if row[stepkey]==0:np.testing.assert_allclose(row[key]['rmse'],ref['rmse'])
                detail.append(dict(mode=name,seed=seed,budget=key,steps=row['steps'],chosen=row[stepkey],
                                   val=best['validation']['rmse'],**row[key]))
        cols=[label]+[','.join(str(r[k]) for r in runs) for k in ['steps','selected240','selected']]
        def arr(k,b='best'):return np.array([r[b][k] for r in runs])
        cols += [f"{arr('rmse','at240').mean():.3f}",f"{arr('rmse').mean():.3f} ± {arr('rmse').std(ddof=1):.3f}"]
        cols += [f'{arr(k).mean():.3f}' for k in ('missing','turn','long_gap')]
        cols += [f'{arr(k).mean():.1%}' for k in ('precision','recall')]
        lines.append('|'+'|'.join(cols)+'|')
    for file,rows in [('metrics.csv',detail),('validation.csv',curves)]:
        with (root/file).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines+=['','前两行学习对照共享所有起点，片段每 16 秒边界都有 GPS。其余配置使用相同的自然起点采样，允许边界失观。仅陀螺仪、GPS、转移矩阵三个配置采用自然缺测和位置损失。','',
            '每批 8 条 320 s 序列，每 16 s 更新一次，每 60 步验证。最少 300 步，连续 240 步未取得至少 0.1% 的累计相对验证改善则提前结束，最多 1000 步。按验证位置误差的绝对最小值选模。','',
            '两种预算共享训练前缀。测试仅 2013-04-05，已用于前期探索。标准差只描述三个随机种子的训练差异。']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(3,3,figsize=(10,7),layout='constrained')
    titles=['Matched reset','Matched carry','Natural gaps','Added outages','Innovation loss','Outages + innovation','Gyro R only','GPS R only','Transition only']
    for ax,name,title in zip(axs.flat,NAMES,titles):
        ax.set_title(title,fontsize=10)
        ax.axvline(240,lw=.9,ls=':',color='#64748b')
        ax.axhline(hist[name,17][0]['validation']['rmse'],c='#64748b',ls='--',lw=.8)
        for seed,c in zip(SEEDS,['#125482','#cf5839','#138676']):
            h=hist[name,seed]
            x=[r['step'] for r in h];y=[r['validation']['rmse'] for r in h]
            ax.plot(x,y,c=c,lw=1.3,label=str(seed))
            ax.scatter(x[np.argmin(y)],min(y),color=c,s=16)
        ax.grid(axis='y',ls=':',alpha=.4)
    fig.supxlabel('Training updates   |   Markers show selected checkpoints',fontsize=10)
    fig.supylabel('Validation position RMSE / m',fontsize=10)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    for ext in ('png','pdf'):fig.savefig(root/f'validation.{ext}',dpi=300,bbox_inches='tight')
if __name__=='__main__':report(*map(Path,sys.argv[1:]))
