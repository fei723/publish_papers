"""Recording-balanced robot results, keeping drive modes and domains distinct."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor.summarize import LABELS,COLORS,METHODS,MAIN
from revision.ablation_plot import half_violin_box_points
from revision.restored_visuals import moving_average


def segments(rows,method):
    selected=[r for r in rows if r['method']==method];result=[]
    for key in sorted({r['trajectory'] for r in selected}):
        rs=[r for r in selected if r['trajectory']==key]
        if any(r['failed'] for r in rs):continue
        first=rs[0];result.append(dict(trajectory=key,session=first['session'],cohort=first['cohort'],split=first['split'],rmse_m=float(np.mean([r['rmse_position_m'] for r in rs])),p95_m=float(np.mean([r['position_error_p95_m'] for r in rs]))))
    return result


def recording_scores(rows):
    return {s:float(np.mean([r['rmse_m'] for r in rows if r['session']==s])) for s in sorted({r['session'] for r in rows})}


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.8,'savefig.facecolor':'white'})
    groups={'primary_SC3':['SC3A','SC3B'],'SC3A':['SC3A'],'SC3B':['SC3B'],'external':['SC4A','SC4B','SC5'],'SC4A':['SC4A'],'SC4B':['SC4B'],'SC5':['SC5']};data={};summaries=[];per_clip=[];allrows=[]
    for sigma in [.02,.05,.10]:
        rows=[]
        for seed in [17,29,41]:
            path=a.runs/f'sigma{round(sigma*100):02d}_seed{seed}';assert (path/'COMPLETE').exists(),str(path);rows+=json.loads((path/'evaluation.json').read_text())['runs']
        data[sigma]=rows;allrows+=rows
        for method in METHODS:
            clips=segments(rows,method);per_clip += [dict(**r,method=method,sigma_m=sigma) for r in clips]
            for group,cohorts in groups.items():
                subset=[r for r in rows if r['method']==method and r['cohort'] in cohorts];values=recording_scores([r for r in clips if r['cohort'] in cohorts]);fail=sum(r['failed'] for r in subset)
                out=dict(group=group,method=method,sigma_m=sigma,recordings=len(values),clips=sum(r['cohort'] in cohorts for r in clips),runs=len(subset),failures=fail,recording_balanced_rmse_cm=100*float(np.mean(list(values.values()))) if values and not fail else None,recording_rmse_m=values)
                if method in ['IMM_KN','IMM_cov_only','IMM_frame']:
                    ok=[r for r in subset if not r['failed']];denom=sum(r['diagnostics']['steps']*4 for r in ok);out['effective_R_projection_fraction']=sum(r['diagnostics']['covariance_projections']['R'] for r in ok)/denom if denom else None
                summaries.append(out)
    (a.output/'summary.json').write_text(json.dumps(dict(statistics='mean repeats/seeds per segment -> segment mean per recording -> equal recording mean; only one held-out date for each domain',results=summaries),indent=2)+'\n')
    def csv_out(name,rows,exclude=()):
        keys=sorted(set().union(*(r.keys() for r in rows))-set(exclude))
        with (a.output/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r.get(k) for k in keys} for r in rows)
    csv_out('summary.csv',summaries,['recording_rmse_m']);csv_out('per_clip.csv',per_clip);csv_out('per_run.csv',allrows,['diagnostics']);csv_out('per_recording.csv',[dict(group=r['group'],method=r['method'],sigma_m=r['sigma_m'],session=s,rmse_cm=100*v) for r in summaries for s,v in r['recording_rmse_m'].items()])
    def save(fig,name):
        for ax in fig.axes:ax.grid(ls=':',color='0.7',alpha=.6,lw=.6);ax.set_axisbelow(True)
        for ext in ['png','pdf']:fig.savefig(a.output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    examples=np.load(a.runs/'sigma05_seed17/examples.npz');manifest=json.loads((a.runs/'sigma05_seed17/example_manifest.json').read_text());style={'IMM_calibrated':'--','IMM_adaptive':'-.','IMM_prob_only':'-','IMM_KN':'-'}
    for cohort in ['SC3A','SC3B','SC4A','SC4B','SC5']:
        prefix=cohort+'__';truth=examples[prefix+'truth'];obs=examples[prefix+'observation'];t=np.arange(len(truth))*.1
        fig,axes=plt.subplots(1,2,figsize=(9.6,3.9),constrained_layout=True);xy,err=axes
        xy.scatter(obs[:,0],obs[:,1],s=5,color=COLORS['Origin'],alpha=.2,label='Measurement');xy.plot(truth[:,0],truth[:,2],color='g',lw=1.8,label='Reference')
        for method in MAIN[1:]:
            estimate=examples[prefix+method];color=COLORS[method];xy.plot(estimate[:,0],estimate[:,2],color=color,ls=style[method],lw=1.25 if method!='IMM_KN' else 1.55,label=LABELS[method]);e=np.linalg.norm(estimate[:,[0,2]]-truth[:,[0,2]],axis=1)*100;err.plot(t[2:],e[2:],color=color,alpha=.12,lw=.45);err.plot(t[2:],moving_average(e[2:],5),color=color,ls=style[method],lw=1.5)
        xy.set_aspect('equal',adjustable='datalim');xy.set(xlabel='X / m',ylabel='Y / m',title=f'(a) {cohort}: first held-out clip');err.set(xlabel='Time / s',ylabel='Planar position error / cm',title='(b) Error and 0.5 s moving average');handles,labels=xy.get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,fontsize=8.5);save(fig,'robot_tracking_'+cohort)
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.7),constrained_layout=True)
    for ax,cohort in zip(axes,['SC3A','SC3B']):
        for j,method in enumerate(MAIN):
            vals=[r['rmse_m']*100 for r in segments(data[.05],method) if r['cohort']==cohort]
            if vals:half_violin_box_points(ax,vals,j,COLORS[method],seed=570+j)
        ax.set(xticks=range(5),xticklabels=['Obs.','Cal.','Adapt.','Mix','Full'],ylabel='Segment RMSE / cm',title=cohort)
    save(fig,'robot_error_distribution')
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.5),constrained_layout=True)
    for ax,group in zip(axes,['SC3A','SC3B','external']):
        for method in MAIN[1:]:
            rs=[next(r for r in summaries if r['group']==group and r['method']==method and r['sigma_m']==s) for s in [.02,.05,.10]];ax.plot([2,5,10],[r['recording_balanced_rmse_cm'] for r in rs],color=COLORS[method],ls=style[method],marker='o',ms=4,lw=1.5,label=LABELS[method])
        ax.set(xlabel='Observation noise standard deviation / cm',ylabel='Recording-balanced RMSE / cm',title=group if group!='external' else 'External SC4/SC5',xticks=[2,5,10])
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=4,fontsize=8.5);save(fig,'robot_noise_sensitivity')
    seed17=[r for r in data[.05] if r['training_seed'] in [None,17] and r['split']=='test'];base={r['trajectory']:r['rmse_m'] for r in segments(seed17,'IMM_calibrated')};fig,ax=plt.subplots(figsize=(7.6,3.6),constrained_layout=True)
    for j,m in enumerate(['IMM_prob_only','IMM_cov_only','IMM_frame','IMM_KN']):
        vals=[r['rmse_m']/base[r['trajectory']] for r in segments(seed17,m)];half_violin_box_points(ax,vals,j,COLORS[m],seed=580+j)
    ax.axhline(1,color='0.35',ls='--',lw=1);ax.set(xticks=range(4),xticklabels=['Mixing only','Covariance only','Single-frame','Full'],ylabel='RMSE / calibrated IMM');save(fig,'robot_ablation')
    prefix='SC3A__';truth=examples[prefix+'truth'];t=np.arange(len(truth))*.1;fig,axes=plt.subplots(3,1,figsize=(8.4,5.7),sharex=True,constrained_layout=True);axes[0].plot(t,np.linalg.norm(truth[:,[1,3]],axis=1),color='k',lw=1.1);axes[0].set(ylabel='Reference speed / (m/s)')
    for ax,m in zip(axes[1:],['IMM_prob_only','IMM_KN']):
        for i,label in enumerate(['CV','CT+','CT-','Damping']):ax.plot(t,examples[prefix+m+'_probabilities'][:,i],lw=1,label=label)
        ax.set(ylabel='Model weight',ylim=(-.03,1.03),title=LABELS[m])
    axes[1].legend(ncol=4,fontsize=8,loc='upper right');axes[-1].set_xlabel('Time / s');save(fig,'robot_model_weights')
    lines=['THOR-MAGNI机器人状态估计实验','主测试：180522 Scenario3，4轮录制/16段；外域：300922 Scenario4/5，12轮录制/59段。','真实机器人QTM刚体轨迹+人工位置噪声；不是机器人IMU/轮速融合；无官方瞬时运动类别标签。','训练/验证/测试按日期分开；沿用原四模型内部参数学习路线，没有根据测试表现修改结构。','统计：噪声/训练种子在片段内平均→录制内片段平均→录制等权；所有失败均报告。','']
    for group in groups:
        lines += [group,'sigma(cm) | 方法 | RMSE(cm) | 失败/运行']
        for s in [.02,.05,.10]:
            for m in METHODS:
                r=next(r for r in summaries if r['group']==group and r['sigma_m']==s and r['method']==m);v=r['recording_balanced_rmse_cm'];lines.append(f"{s*100:g} | {LABELS[m]} | {v:.4f} | {r['failures']}/{r['runs']}" if v is not None else f"{s*100:g} | {LABELS[m]} | FAILED | {r['failures']}/{r['runs']}")
        lines.append('')
    lines += ['曲线示例均是各工况预定的首个合格测试片段，不按效果挑选。0.5s均值仅用于显示，统计不平滑。','Mix/Full三个训练种子；Cov/Frame仅种子17，消融图统一种子17。','原始3B训练录制120522_SC3B_R2无合格连续片段，预处理审计保留排除原因。','主测试仅一个日期，外域测试也只有一个日期；不宣称跨多机器人或广泛人群显著优势。']
    (a.output/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:5]));print('Primary 5cm:',[(LABELS[r['method']],r['recording_balanced_rmse_cm']) for r in summaries if r['group']=='primary_SC3' and r['sigma_m']==.05])
if __name__=='__main__':main()
