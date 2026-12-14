"""Read-only matrix aggregation and plots; seed SD is not date uncertainty."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

LABELS={'calibrated':'Calibrated IMM','adaptive':'Adaptive IMM','mismatch':'Mismatched IMM','knet':'KalmanNet','split':'Split-KalmanNet','immkn':'IMM-KN v2'}
COLORS={'calibrated':'#6B7280','adaptive':'#2A9D8F','mismatch':'#C84B31','knet':'#8268A0','split':'#C99742','immkn':'#0F4C81'}


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output
    state=json.loads((out/'STATUS.json').read_text());rows=[];per_seed=[];groups={}
    for j in state['jobs']:
        if j['id']=='classical':
            files=(out/'classical').glob('*/*/evaluation.json')
            cases=[(f.parent.parent.name,None,f.parent.name,f) for f in files]
        else:
            method=j['id'].split('_seed')[0];seed=int(j['id'].split('_seed')[1]);cases=[(method,seed,f.parent.name,f) for f in (out/j['id']).glob('*/evaluation.json')]
        for method,seed,condition,f in cases:
            r=json.loads(f.read_text());per_seed.append(dict(method=method,seed=seed,condition=condition,**r))
            groups.setdefault((condition,method),[]).append(r)
            rows.extend(dict(method=method,seed=seed,condition=condition,**v) for v in r['rows'])
    table=[]
    for (condition,m),v in groups.items():
        values=[r['mean_date_rmse_m'] for r in v];valid=all(x is not None for x in values);expected=1 if m in ('calibrated','adaptive','mismatch') else 3
        table.append(dict(condition=condition,method=m,runs_available=len(v),expected_runs=expected,mean_date_rmse_m=float(np.mean(values)) if valid else None,seed_sd_m=float(np.std(values,ddof=1)) if valid and len(values)>1 else None,failed_date_runs=sum(r['failed'] for r in v),complete=len(v)==expected))
    (out/'PER_DATE.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');(out/'SUMMARY.json').write_text(json.dumps(table,indent=2,allow_nan=False)+'\n')
    lines=['# NCLT 六方法三种子比较','',f'运行状态：{state["phase"]}。神经方法3训练种子，传统方法一次确定性评测。统计为逐日期RMSE等权均值；seed SD不是测试日期置信区间。','', '| 条件 | 方法 | 已完成/计划 | RMSE / m | seed SD / m | 失败日期 |','|---|---|---:|---:|---:|---:|']
    for r in table:lines.append(f'| {r["condition"]} | {LABELS[r["method"]]} | {r["runs_available"]}/{r["expected_runs"]} | {r["mean_date_rmse_m"]} | {r["seed_sd_m"]} | {r["failed_date_runs"]} |')
    lines += ['','达到更新上限不自动等于收敛，详见各job的`training_summary.json`。失败保留，未完成方法不填入正式总表。原小预算seed17结果另存，不混入此矩阵。']
    (out/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for i,m in enumerate(LABELS):
        r=next((x for x in table if x['method']==m and x['condition']=='gps'),None)
        if r and r['mean_date_rmse_m'] is not None:
            ax[0].barh(i,r['mean_date_rmse_m'],xerr=r['seed_sd_m'] or 0,color=COLORS[m],capsize=3)
    ax[0].set_yticks(range(len(LABELS)),list(LABELS.values()));ax[0].invert_yaxis();ax[0].set_xlabel('Mean per-date position RMSE / m')
    for m in ('knet','split','immkn'):
        for seed in (17,29,41):
            path=out/f'{m}_seed{seed}'/'training.json'
            if path.exists():
                h=json.loads(path.read_text());h=[r for r in h if r['validation_rmse_m'] is not None]
                ax[1].plot([r['step'] for r in h],[r['validation_rmse_m'] for r in h],color=COLORS[m],ls={17:'-',29:'--',41:':'}[seed],label=f'{LABELS[m]}, {seed}',lw=1.)
    ax[1].set_xlabel('Training update');ax[1].set_ylabel('Full-date validation RMSE / m')
    if ax[1].lines:ax[1].legend(fontsize=6,frameon=False,ncol=2)
    for axis in ax:axis.grid(ls='--',color='#E5E7EB');axis.set_axisbelow(True)
    for ext in ('png','pdf'):fig.savefig(out/f'matrix_comparison.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(10,9),layout='constrained')
    for row,m in enumerate(('knet','split','immkn')):
        for seed in (17,29,41):
            path=out/f'{m}_seed{seed}'/'training.json'
            if not path.exists():continue
            h=json.loads(path.read_text());train=[v for v in h if v.get('loss') is not None];val=[v for v in h if v['validation_rmse_m'] is not None];style={17:'-',29:'--',41:':'}[seed]
            axes[row,0].plot([v['step'] for v in train],[v['loss'] for v in train],color=COLORS[m],ls=style,label=str(seed))
            axes[row,1].plot([v['step'] for v in val],[v['validation_rmse_m'] for v in val],color=COLORS[m],ls=style,label=str(seed))
        axes[row,0].set_ylabel(LABELS[m]+'\nNormalized position loss');axes[row,1].set_ylabel('Validation position RMSE / m')
        for col in range(2):
            axes[row,col].set_xlabel('Update');axes[row,col].grid(ls='--',color='#E5E7EB');axes[row,col].set_axisbelow(True)
            if axes[row,col].lines:axes[row,col].legend(title='Seed',fontsize=7,frameon=False)
    for ext in ('png','pdf'):fig.savefig(out/f'training_curves.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print('Report:',out/'REPORT_zh.md')

if __name__=='__main__':main()
