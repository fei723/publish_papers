"""Describe the frozen THOR pilot; no significance claim from two test recordings."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.ablation_plot import half_violin_box_points
from revision.restored_visuals import moving_average
METHODS=['Origin','IMM_calibrated','IMM_adaptive','IMM_prob_only','IMM_KN','IMM_cov_only','IMM_frame']
MAIN=METHODS[:5]
LABELS={'Origin':'Measurement','IMM_calibrated':'Calibrated IMM','IMM_adaptive':'Adaptive IMM','IMM_prob_only':'Mixing only','IMM_KN':'Full (IMM-KN)','IMM_cov_only':'Covariance only','IMM_frame':'Single-frame'}
COLORS={'Origin':'#8C8C8C','IMM_calibrated':'tab:orange','IMM_adaptive':'tab:purple','IMM_prob_only':'#009B95','IMM_KN':'b','IMM_cov_only':'r','IMM_frame':'#A6761D'}


def segment_values(rows,method):
 group=[r for r in rows if r['method']==method];result=[]
 for key in sorted({r['trajectory'] for r in group}):
  selected=[r for r in group if r['trajectory']==key]
  if any(r['failed'] for r in selected):continue
  first=selected[0];result.append(dict(trajectory=key,session=first['session'],helmet=first['helmet'],rmse_m=float(np.mean([r['rmse_position_m'] for r in selected])),p95_m=float(np.mean([r['position_error_p95_m'] for r in selected]))))
 return result


def recording_means(segments,key='rmse_m'):
 result={}
 for session in sorted({r['session'] for r in segments}):
  heads=sorted({r['helmet'] for r in segments if r['session']==session})
  result[session]=float(np.mean([np.mean([r[key] for r in segments if r['session']==session and r['helmet']==helmet]) for helmet in heads]))
 return result


def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.8,'savefig.facecolor':'white'})
 data={};summary={};allrows=[];flat=[]
 for sigma in [.02,.05,.10]:
  rows=[]
  for seed in [17,29,41]:
   path=a.runs/f'sigma{round(sigma*100):02d}_seed{seed}'
   if not (path/'COMPLETE').exists():raise RuntimeError('Incomplete run '+str(path))
   rows+=json.loads((path/'evaluation.json').read_text())['runs']
  data[sigma]=rows;allrows+=rows;summary[str(sigma)]={}
  for method in METHODS:
   selected=[r for r in rows if r['method']==method];segments=segment_values(rows,method);recordings=recording_means(segments);fail=sum(r['failed'] for r in selected)
   metrics=dict(method=method,sigma_m=sigma,successful_runs=len(selected)-fail,failed_runs=fail,fully_scored_segments=len(segments),recording_means_m=recordings,recording_balanced_rmse_m=float(np.mean(list(recordings.values()))) if not fail and recordings else None,segment_mean_rmse_m=float(np.mean([r['rmse_m'] for r in segments])) if segments else None,recording_balanced_p95_m=float(np.mean(list(recording_means(segments,'p95_m').values()))) if not fail and segments else None)
   if method in ['IMM_KN','IMM_cov_only','IMM_frame']:
    ok=[r for r in selected if not r['failed']];denom=sum(r['diagnostics']['steps']*4 for r in ok)
    metrics['effective_R_projection_fraction']=sum(r['diagnostics']['covariance_projections']['R'] for r in ok)/denom if denom else None
   summary[str(sigma)][method]=metrics;flat.append({k:v for k,v in metrics.items() if k!='recording_means_m'})
 (a.output/'summary.json').write_text(json.dumps(dict(protocol='Frozen 4/2/2 session split; 2 held-out recordings; semi-synthetic observations; nominal R fixed at 5 cm',statistics='Repeat/seed mean per segment -> segment mean per person-recording -> person mean per recording -> mean of 2 recordings; no population significance claim',conditions=summary),indent=2)+'\n')
 with (a.output/'summary.csv').open('w',newline='') as f:
  fields=sorted(set().union(*(r.keys() for r in flat)));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
 with (a.output/'per_run.csv').open('w',newline='') as f:
  keys=sorted(set().union(*(r.keys() for r in allrows if isinstance(r,dict)))-{'diagnostics'});w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r.get(k) for k in keys} for r in allrows)
 def save(fig,name):
  for ax in fig.axes:ax.grid(ls=':',color='0.7',alpha=.6,lw=.6);ax.set_axisbelow(True)
  for ext in ['png','pdf']:fig.savefig(a.output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
  plt.close(fig)
 # Predeclared first test segment, training seed 17 and first noise realization.
 z=np.load(a.runs/'sigma05_seed17/example.npz');truth=z['truth'];t=np.arange(len(truth))*.1
 fig,axes=plt.subplots(1,2,figsize=(7.4,3.55),layout='constrained')
 axes[0].scatter(z['observation'][:,0],z['observation'][:,1],s=5,c='0.72',alpha=.4,label='Measurement');axes[0].plot(truth[:,0],truth[:,2],color='g',lw=1.8,label='Reference')
 for method in MAIN[1:]:axes[0].plot(z[method][:,0],z[method][:,2],color=COLORS[method],ls='--' if method=='IMM_calibrated' else '-.' if method=='IMM_adaptive' else '-',lw=1.3,label=LABELS[method])
 axes[0].set(xlabel='X / m',ylabel='Y / m',title='(a) First held-out trajectory');axes[0].set_aspect('equal')
 for method in MAIN:
  error=np.linalg.norm(z[method][2:,[0,2]]-truth[2:,[0,2]],axis=1)*100
  axes[1].plot(t[2:],error,color=COLORS[method],alpha=.16,lw=.4);axes[1].plot(t[2:],moving_average(error,5),color=COLORS[method],lw=1.35,label=LABELS[method])
 axes[1].set(xlabel='Time / s',ylabel='Planar position error / cm',title='(b) Error and 0.5 s moving average')
 handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='outside upper center',ncols=3,fontsize=8,framealpha=.9);save(fig,'thor_tracking')
 fig,axes=plt.subplots(1,3,figsize=(7.4,3.25),layout='constrained')
 for panel,(sigma,ax) in enumerate(zip([.02,.05,.10],axes)):
  for pos,method in enumerate(MAIN,1):
   segments=segment_values(data[sigma],method);values=np.array([r['rmse_m'] for r in segments])*100
   if len(values):half_violin_box_points(ax,values,pos,COLORS[method],2600+10*panel+pos)
  ax.set_xticks(range(1,6),['Obs.','Cal.','Adapt.','Mix','Full']);ax.tick_params(axis='x',labelsize=8);ax.set(xlim=(.55,5.55),ylabel='Segment RMSE / cm',title=f'Noise σ = {sigma*100:g} cm')
 save(fig,'thor_error_distribution')
 fig,ax=plt.subplots(figsize=(6.8,3.25),layout='constrained')
 for method in MAIN:
  y=[summary[str(s)][method]['recording_balanced_rmse_m'] for s in [.02,.05,.10]]
  ax.plot([2,5,10],[v*100 if v is not None else np.nan for v in y],color=COLORS[method],marker='o',lw=1.5,label=LABELS[method])
 ax.set(xlabel='Observation noise σ / cm',ylabel='Recording-balanced RMSE / cm',xticks=[2,5,10]);fig.legend(loc='outside upper center',ncols=3,fontsize=8);save(fig,'thor_noise_sensitivity')
 rows=[r for r in data[.05] if r['training_seed'] in [None,17]];baseline={r['trajectory']:r['rmse_m'] for r in segment_values(rows,'IMM_calibrated')};fig,ax=plt.subplots(figsize=(6.8,3.25),layout='constrained')
 for pos,method in enumerate(['IMM_prob_only','IMM_cov_only','IMM_frame','IMM_KN'],1):
  seg=segment_values(rows,method);ratios=np.array([r['rmse_m']/baseline[r['trajectory']] for r in seg if r['trajectory'] in baseline]);half_violin_box_points(ax,ratios,pos,COLORS[method],400+pos)
 ax.axhline(1,color='.35',ls='--',lw=.9);ax.set(xlim=(.55,4.55),ylabel='RMSE / calibrated IMM',xticks=[1,2,3,4],xticklabels=['Mixing only','Covariance only','Single-frame','Full']);save(fig,'thor_ablation')
 fig,axes=plt.subplots(3,1,figsize=(6.8,4.6),sharex=True,layout='constrained');axes[0].plot(t,np.linalg.norm(truth[:,[1,3]],axis=1),c='.35',lw=1.2);axes[0].set_ylabel('Ref. speed / (m/s)')
 for ax,method in zip(axes[1:],['IMM_prob_only','IMM_KN']):
  for j,(name,c) in enumerate(zip(['CV','CT+','CT−','Damping'],['b','g','tab:orange','tab:purple'])):ax.plot(t,z[method+'_probabilities'][:,j],color=c,lw=1,label=name)
  ax.set(ylabel='Weight',ylim=(-.02,1.05),title=LABELS[method]+' (no ground-truth mode labels)')
 handles,names=axes[1].get_legend_handles_labels();fig.legend(handles,names,loc='outside upper center',ncols=4,fontsize=8);axes[-1].set_xlabel('Time / s');save(fig,'thor_model_weights')
 text=['THOR先导实验结果','', '测试为预先留出的2轮录制，共32段；重复噪声/训练种子不增加独立录制数。','主要指标：先按片段、人物、录制逐级平均，最后对两轮录制取均值。','训练观测标准差5cm；全部方法在测试时保持标称R=(5cm)^2 I，不向滤波器传入敏感性条件的实际噪声。','', '观测噪声 | 方法 | 录制平衡平均RMSE(cm) | 失败/运行数']
 for sigma in [.02,.05,.10]:
  for method in METHODS:
   m=summary[str(sigma)][method];value=m['recording_balanced_rmse_m'];text.append(f"{sigma*100:g}cm | {LABELS[method]} | {value*100:.4f} | {m['failed_runs']}/{m['failed_runs']+m['successful_runs']}" if value is not None else f"{sigma*100:g}cm | {LABELS[method]} | 存在失败，不汇总为完整得分 | {m['failed_runs']}")
 text += ['', '图像说明：thor_tracking为预定首条测试轨迹；thor_error_distribution为片段分布，散点不等于独立录制；thor_noise_sensitivity为录制平衡均值；thor_ablation只比较种子17；thor_model_weights仅作定性诊断，没有CV/CT真值。','图中0.5s平滑为10Hz下5帧，原始误差同时保留；全部误差统计未经显示平滑。','这里使用官方头盔刚体参考位置+人工观测噪声，不是RGB-D检测或真实传感器融合结果。']
 (a.output/'RESULTS.txt').write_text('\n'.join(text)+'\n');print('\n'.join(text[:17]))
if __name__=='__main__':main()
