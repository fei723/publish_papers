"""Paired trajectory-level comparisons against all previous corrected formal baselines."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.ablation_plot import half_violin_box_points
from revision.restored_visuals import moving_average
METHODS=['IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_KN','Joint_QR']
LABEL={'IMM_calibrated':'Calibrated IMM','IMM_adaptive':'Adaptive IMM','IMM_mismatch':'Mismatched IMM','IMM_KN':'Previous full IMM-KN','Joint_QR':'Joint-QR'}
COLOR={'IMM_calibrated':'tab:orange','IMM_adaptive':'tab:purple','IMM_mismatch':'.5','IMM_KN':'r','Joint_QR':'b'}


def trajectory_values(rows,method,key='rmse_position_m'):
    group=[r for r in rows if r['method']==method];result={}
    for identifier in sorted({r['trajectory'] for r in group},key=str):
        entries=[r for r in group if r['trajectory']==identifier]
        if not any(r['failed'] for r in entries) and all(key in r for r in entries):result[identifier]=float(np.mean([r[key] for r in entries]))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--artifact',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);allrows=[];summary={};table=[]
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.8,'savefig.facecolor':'white'})
    def save(fig,name):
        for ax in fig.axes:ax.grid(ls=':',color='.7',alpha=.6,lw=.6);ax.set_axisbelow(True)
        for ext in ['png','pdf']:fig.savefig(a.output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    for kind in ['cvct','rml','mujoco']:
        rows=[]
        for seed in [17,29,41]:
            old=a.artifact/f'runs/final_{kind}_seed{seed}';rows+=[r for r in json.loads((old/'evaluation.json').read_text())['runs'] if r['method'] in METHODS]
            new=a.runs/f'evaluation/{kind}_seed{seed}';assert (new/'COMPLETE').exists(),new;rows+=json.loads((new/'evaluation.json').read_text())['runs']
        allrows += [dict(dataset=kind,**r) for r in rows];methods={}
        for method in METHODS:
            selected=[r for r in rows if r['method']==method];values=trajectory_values(rows,method);fail=sum(r['failed'] for r in selected);v=np.array(list(values.values()));samples=np.random.default_rng(0).choice(v,(2000,len(v)),replace=True).mean(1) if len(v) else None
            out=dict(runs=len(selected),failures=fail,trajectories=len(values),mean_rmse_position_m=float(v.mean()) if len(v) and not fail else None,bootstrap_ci95_m=np.percentile(samples,[2.5,97.5]).tolist() if samples is not None and not fail else None)
            for metric in ['rmse_x_m','rmse_y_m','mode_accuracy','balanced_mode_accuracy','mode_brier','coverage95','switch_miss_fraction']:
                vv=trajectory_values(rows,method,metric)
                if vv:out['mean_'+metric]=float(np.mean(list(vv.values())))
            methods[method]=out;table.append(dict(dataset=kind,method=method,**{k:v for k,v in out.items() if not isinstance(v,(list,dict))}))
        paired={};new=trajectory_values(rows,'Joint_QR')
        for method in METHODS[:-1]:
            base=trajectory_values(rows,method);ids=sorted(set(new)&set(base),key=str);nv=np.array([new[i] for i in ids]);bv=np.array([base[i] for i in ids]);index=np.random.default_rng(17).integers(0,len(ids),(2000,len(ids)));reductions=100*(1-nv[index].mean(1)/bv[index].mean(1));paired[method]=dict(trajectories=len(ids),rmse_reduction_percent=float(100*(1-nv.mean()/bv.mean())),paired_bootstrap_ci95_percent=np.percentile(reductions,[2.5,97.5]).tolist(),trajectory_wins=int(np.sum(nv<bv)),trajectory_ties=int(np.sum(np.isclose(nv,bv,rtol=0,atol=1e-10))))
        summary[kind]=dict(methods=methods,paired_reductions=paired,selected_steps={str(seed):json.loads((a.runs/f'models/{kind}_seed{seed}/training.json').read_text())['selected_step'] for seed in [17,29,41]})
        old=np.load(a.artifact/f'runs/final_{kind}_seed17/example.npz');newpack=np.load(a.runs/f'evaluation/{kind}_seed17/example.npz');truth=old['truth'];pos=[0,1] if kind=='rml' else [0,2];dt=1/30 if kind=='rml' else .1 if kind=='mujoco' else 1.;t=np.arange(len(truth))*dt;factor=100 if kind=='mujoco' else 1;unit='cm' if kind=='mujoco' else 'm';window=15 if kind=='rml' else 5 if kind=='mujoco' else 1
        fig,axes=plt.subplots(1,2,figsize=(9.3,3.6),constrained_layout=True);axes[0].plot(truth[:,pos[0]],truth[:,pos[1]],color='g',lw=1.6,label='Reference')
        for method in METHODS:
            est=newpack['Joint_QR'] if method=='Joint_QR' else old[method];ls='-' if method=='Joint_QR' else ':' if method in ['IMM_KN','IMM_mismatch'] else '--' if method=='IMM_calibrated' else '-.';axes[0].plot(est[:,pos[0]],est[:,pos[1]],color=COLOR[method],ls=ls,lw=1.2 if method!='Joint_QR' else 1.65,label=LABEL[method]);error=np.linalg.norm(est[:,pos]-truth[:,pos],axis=1)*factor;axes[1].plot(t[2:],error[2:],color=COLOR[method],alpha=.12,lw=.45);axes[1].plot(t[2:],moving_average(error[2:],window),color=COLOR[method],ls=ls,lw=1.4)
        axes[0].set(xlabel='X / m',ylabel='Y / m',title='Fixed first holdout trajectory');axes[0].set_aspect('equal',adjustable='box');axes[1].set(xlabel='Time / s',ylabel=f'Planar position error / {unit}',title='0.5 s moving average' if window>1 else 'Raw position error');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,fontsize=8);save(fig,'tracking_'+kind)
    (a.output/'summary.json').write_text(json.dumps(dict(scope='Exploratory dataset-specific retraining on original already-inspected formal holdouts; not zero-shot transfer or blind confirmation',statistics='Average training seeds/noise repeats within trajectories before equal trajectory mean and paired trajectory bootstrap',datasets=summary),indent=2)+'\n')
    keys=sorted(set().union(*(r.keys() for r in table)))
    with (a.output/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(table)
    keys=sorted(set().union(*(r.keys() for r in allrows))-{'diagnostics','mode_confusion'})
    with (a.output/'per_run.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r.get(k) for k in keys} for r in allrows)
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.7),constrained_layout=True)
    for ax,kind in zip(axes,['cvct','rml','mujoco']):
        rows=[r for r in allrows if r['dataset']==kind];factor=100 if kind=='mujoco' else 1
        for j,m in enumerate(METHODS):half_violin_box_points(ax,[v*factor for v in trajectory_values(rows,m).values()],j,COLOR[m],seed=710+j)
        ax.set(xticks=range(5),xticklabels=['Cal.','Adapt.','Mismatch','Old full','Joint-QR'],ylabel='Planar RMSE / '+('cm' if kind=='mujoco' else 'm'),title={'cvct':'CV/CT, 50 trajectories','rml':'RML-7, 50 trajectories','mujoco':'MuJoCo, 30 trajectories'}[kind]);ax.tick_params(axis='x',labelrotation=15)
    save(fig,'rmse_distributions')
    lines=['联合Q/R架构对之前三组正式实验的探索性复测','原论文和原图保持不变。按原正式划分分别重训，不是MAGNI权重零样本迁移。','130条测试轨迹，三种子；MuJoCo每轨迹三次噪声重复。相同原始观测、初始化及RMSE计算；未使用未来信息或真值初始化。','测试集此前已经看过，结果不是新盲测。统计先片段内平均种子/重复，再对轨迹等权。','方法 | CV/CT(m) | RML-7(m) | MuJoCo(cm)']
    for method in METHODS:
        values=[summary[k]['methods'][method]['mean_rmse_position_m']*(100 if k=='mujoco' else 1) for k in ['cvct','rml','mujoco']];lines.append(LABEL[method]+' | '+' | '.join(f'{v:.5f}' for v in values))
    for kind in ['cvct','rml','mujoco']:
        lines += ['',kind+'：相对传统基线的RMSE下降比例（负数为退化）']
        for m in ['IMM_calibrated','IMM_adaptive','IMM_mismatch']:r=summary[kind]['paired_reductions'][m];lines.append(f"{LABEL[m]}: {r['rmse_reduction_percent']:.3f}%, 配对轨迹bootstrap95%区间{r['paired_bootstrap_ci95_percent']}, 胜出{r['trajectory_wins']}/{r['trajectories']}")
        lines.append('各种子所选更新次数：'+str(summary[kind]['selected_steps']))
    lines += ['',f"重要诊断：RML-7 Joint-QR标称95%位置区域的实际覆盖率为{summary['rml']['methods']['Joint_QR']['mean_coverage95']*100:.2f}%；其位置误差改善不能等同于概率校准，协方差仍偏乐观。",'MuJoCo相对标定IMM的配对改善区间包含零，不据此宣称可靠超越。','区间只反映所选轨迹的重采样，不应扩展为跨机器人或跨环境的总体保证。','RML-7无官方瞬时模型标签；MuJoCo标签为指令类别，模型概率不能直接等同真实动力学模态。','图中平滑仅用于显示，所有统计使用原始未平滑误差。覆盖率为经验诊断，不自动代表概率校准。']
    (a.output/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
