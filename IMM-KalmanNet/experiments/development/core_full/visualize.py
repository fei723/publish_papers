"""New result figures using the established serif typography and method colors."""
from collections import defaultdict
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAMES={'IMM_calibrated':'Calibrated IMM','IMM_adaptive':'Adaptive IMM','IMM_mismatch':'Mismatched IMM','knet':'KalmanNet','split':'Split-KalmanNet','ensknets':'EnsKNets','immkn':'IMM-KN','EKF':'EKF','DR':'DR'}
COLORS={'IMM_calibrated':'#CA933E','IMM_adaptive':'#8973A8','IMM_mismatch':'#8A8D93','knet':'#C84B31','split':'#2A9D8F','ensknets':'#76532E','immkn':'#0F4C81','EKF':'#374151','DR':'#9CA3AF'}


def style():
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'axes.labelsize':10,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})


def save(fig,path):
 for ext in ('png','pdf'):fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)


def training_figures(root,output,only=None):
 style();output.mkdir(parents=True,exist_ok=True)
 for dataset in ('cvct','magni','mujoco','nclt'):
  for method in ('knet','split','ensknets','immkn'):
   if only is not None and (dataset,method)!=only:continue
   base=root/'training'/dataset/method
   files=list(base.rglob('training.json')) if base.exists() else []
   if not files:continue
   stages=sorted({p.parent.name if p.parent.name.startswith('expert') else 'main' for p in files})
   fig,axes=plt.subplots(2,len(stages),figsize=(4*len(stages),6),squeeze=False,constrained_layout=True)
   for col,stage in enumerate(stages):
    for seed,color in zip((17,29,41),('#0F4C81','#CA933E','#2A9D8F')):
     folder=base/f'seed{seed}';path=folder/('' if stage=='main' else stage)/'training.json'
     if not path.exists():continue
     h=json.loads(path.read_text()).get('history',[])
     points=[r for r in h if r.get('loss_mean',r.get('loss')) is not None]
     if points:axes[0,col].plot([r['step'] for r in points],[r.get('loss_mean',r.get('loss')) for r in points],color=color,lw=1.4,label=f'Seed {seed}')
     points=[r for r in h if r.get('validation_rmse_m') is not None]
     if points:axes[1,col].plot([r['step'] for r in points],[r['validation_rmse_m'] for r in points],color=color,lw=1.4,label=f'Seed {seed}')
    for ax in axes[:,col]:
     ax.grid(color='#E5E7EB',ls='--',lw=.6);ax.set_axisbelow(True);ax.set_xlabel('Training updates')
     if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,fontsize=8)
    axes[0,col].set_title(stage);axes[0,col].set_ylabel('Training loss');axes[1,col].set_ylabel('Full-validation position RMSE / m')
   save(fig,output/f'{dataset}_{method}_training')


def results(root,output):
 style();output.mkdir(parents=True,exist_ok=True);rows=[];groups=defaultdict(list)
 for p in sorted((root/'evaluation').glob('*/evaluation.json')):
  meta=json.loads((p.parent/'protocol.json').read_text());result=json.loads(p.read_text())
  item=dict(dataset=meta['dataset'],method=meta['method'],seed=meta['seed'],condition=p.parent.name.split('__')[0],failed=result['failed'],position_rmse_m=result['group_balanced_position_rmse_m'],velocity_rmse_m_s=result['group_balanced_velocity_rmse_m_s'],milliseconds_per_step=1000*sum(r['seconds'] for r in result['rows'])/sum(r['samples'] for r in result['rows']))
  rows.append(item);groups[(item['dataset'],item['method'],item['condition'])].append(item)
 summary=[]
 for (dataset,method,condition),entries in groups.items():
  values=[r['position_rmse_m'] for r in entries if r['position_rmse_m'] is not None];vel=[r['velocity_rmse_m_s'] for r in entries if r['velocity_rmse_m_s'] is not None]
  bad=sum(r['failed'] for r in entries)
  summary.append(dict(dataset=dataset,method=method,condition=condition,seeds=[r['seed'] for r in entries],failed_trials=bad,position_mean_m=None if bad else float(np.mean(values)),position_seed_sd_m=None if bad or len(values)<2 else float(np.std(values,ddof=1)),velocity_mean_m_s=None if bad else float(np.mean(vel)),velocity_seed_sd_m_s=None if bad or len(vel)<2 else float(np.std(vel,ddof=1)),milliseconds_per_step=float(np.mean([r['milliseconds_per_step'] for r in entries]))))
 for name,data in [('per_seed',rows),('summary',summary)]:
  (output/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
  if data:
   with (output/f'{name}.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
 if not summary:return
 fig,axes=plt.subplots(1,4,figsize=(15,4.3),constrained_layout=True)
 for ax,dataset in zip(axes,('cvct','magni','mujoco','nclt')):
  selected=[r for r in summary if r['dataset']==dataset and r['condition']=='nominal']
  selected.sort(key=lambda r:list(NAMES).index(r['method']))
  for j,r in enumerate(selected):
   if r['position_mean_m'] is None:ax.text(.5,j,'Failed',va='center');continue
   ax.errorbar(r['position_mean_m'],j,xerr=r['position_seed_sd_m'] or 0,fmt='o',color=COLORS[r['method']],capsize=3,ms=6 if r['method']=='immkn' else 4)
  ax.set_yticks(range(len(selected)),[NAMES[r['method']] for r in selected]);ax.invert_yaxis();ax.set_title(dataset.upper());ax.set_xlabel('Position RMSE / m');ax.grid(axis='x',color='#E5E7EB',ls='--',lw=.6);ax.set_axisbelow(True)
 save(fig,output/'nominal_comparison')
 # Preserve independent unit: dates/recordings, rather than pooled clips/noise seeds.
 fig,axes=plt.subplots(1,4,figsize=(15,4),constrained_layout=True)
 for ax,dataset in zip(axes,('cvct','magni','mujoco','nclt')):
  collection=defaultdict(lambda:defaultdict(list))
  for p in (root/'evaluation').glob(f'nominal__{dataset}__*/evaluation.json'):
   meta=json.loads((p.parent/'protocol.json').read_text());data=json.loads(p.read_text())
   for row in data['rows']:
    if row['failure'] is None:collection[meta['method']][row['group']].append(row['rmse_position_m'])
  methods=sorted(collection,key=lambda m:list(NAMES).index(m))
  for j,m in enumerate(methods):
   values=np.array([np.mean(v) for v in collection[m].values()])
   if len(values)>=10:
    violin=ax.violinplot(values,positions=[j],showextrema=False,widths=.7)
    for body in violin['bodies']:body.set_facecolor(COLORS[m]);body.set_edgecolor(COLORS[m]);body.set_alpha(.35)
    ax.boxplot(values,positions=[j],widths=.16,showfliers=False,medianprops=dict(color=COLORS[m],linewidth=1.5))
   else:
    ax.scatter(np.full(len(values),j),values,s=18,color=COLORS[m],alpha=.8)
   ax.scatter([j],[values.mean()],marker='D',s=17,color=COLORS[m])
  ax.set_xticks(range(len(methods)),[NAMES[m] for m in methods],rotation=45,ha='right');ax.set_title(dataset.upper());ax.set_ylabel('Position RMSE / m');ax.grid(axis='y',color='#E5E7EB',ls='--',lw=.6);ax.set_axisbelow(True)
 save(fig,output/'independent_unit_distribution')
 (output/'README.md').write_text('Full-sequence held-out comparison. Neural values are means over seeds17/29/41; error bars are sample SD, not confidence intervals. Distribution units are trajectories (CVCT/MuJoCo), original recordings (MAGNI), dates (NCLT). Failed trials are retained. No paper figures were overwritten.\n')
