"""One final-data source for figures, tables, abstracts and revision records."""
import argparse,json,csv,sys,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.aggregation import aggregate
COLORS={'Origin':'#8C8C8C','IMM_calibrated':'#FF7F0E','IMM_adaptive':'#9467BD','IMM_mismatch':'#FF0000','IMM_KN':'#0000FF','IMM_prob_only':'#FF7F0E','IMM_cov_only':'#FF0000','IMM_frame':'#8C8C8C'}
LABELS={'Origin':'Measurement','IMM_calibrated':'Calibrated IMM','IMM_adaptive':'Adaptive IMM','IMM_mismatch':'Mismatched IMM','IMM_KN':'IMM-KN','IMM_prob_only':'Mixing only','IMM_cov_only':'Covariance only','IMM_frame':'Single-frame'}
KINDS=['cvct','rml','mujoco'];TITLES=['CV/CT','RML-7','MuJoCo'];MAIN=['Origin','IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_KN'];ABL=['IMM_prob_only','IMM_cov_only','IMM_frame','IMM_KN']


def per_trajectory(rows,method):
    r=[r for r in rows if r['method']==method and not r['failed']];ids=sorted(set(z['trajectory'] for z in r))
    return {i:float(np.mean([z['rmse_position_m'] for z in r if z['trajectory']==i])) for i in ids}


def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--sync-manuscripts',action='store_true',help='Update both manuscript figures/tables from this summary');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,'axes.labelsize':10,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':True,'axes.spines.right':True,'axes.edgecolor':'black','axes.linewidth':0.8,'pdf.fonttype':42,'savefig.facecolor':'white'})
 data={};summary={}
 for kind in KINDS:
  rows=[];protocols=[]
  for seed in [17,29,41]:
   path=a.runs/f'final_{kind}_seed{seed}'
   if not (path/'COMPLETE').exists():raise RuntimeError(f'Incomplete final run {path}')
   part=json.loads((path/'evaluation.json').read_text());rows+=part['runs'];protocols.append(json.loads((path/'protocol.json').read_text()))
  data[kind]=rows;summary[kind]=dict(methods=aggregate(rows),training_seeds=[17,29,41],protocol=protocols[0],ablations=aggregate([r for r in rows if r['training_seed'] in [None,17]]))
  kn=per_trajectory(rows,'IMM_KN');comparison={}
  for method in ['IMM_calibrated','IMM_adaptive','IMM_mismatch','Origin']:
   ref=per_trajectory(rows,method);ids=sorted(set(ref)&set(kn));x=np.array([ref[i] for i in ids]);y=np.array([kn[i] for i in ids]);rng=np.random.default_rng(2);indices=rng.integers(0,len(ids),(2000,len(ids)))
   gains=(1-y[indices].mean(1)/x[indices].mean(1))*100
   comparison[method]=dict(mean_reduction_percent=float((1-y.mean()/x.mean())*100),paired_bootstrap_ci95_percent=np.percentile(gains,[2.5,97.5]).tolist(),wins=int(np.sum(y<x)),paired_trajectories=len(ids))
  summary[kind]['paired_comparisons']=comparison
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2));flat=[]
 for kind,rows in data.items():
  for r in rows:flat.append(dict(dataset=kind,**{k:v for k,v in r.items() if isinstance(v,(str,int,float,bool)) or v is None}))
 keys=sorted(set().union(*(r.keys() for r in flat)))
 with (a.output/'per_run.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(flat)
 def finish(fig,name):
  for ax in fig.axes:ax.grid(color='0.7',ls=':',lw=.6,alpha=.6);ax.set_axisbelow(True)
  for ext in ['pdf','png']:fig.savefig(a.output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
  plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(7.4,2.7),layout='constrained')
 for kind,title,ax in zip(KINDS,TITLES,axes):
  scale=100 if kind=='mujoco' else 1
  for method in MAIN:
   vals=np.array(list(per_trajectory(data[kind],method).values()))*scale;vals.sort();ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',color=COLORS[method],label=LABELS[method],lw=1.6 if method=='IMM_KN' else 1.2,ls='--' if method in ['IMM_adaptive','IMM_mismatch'] else '-')
  ax.set(title=title,xlabel='Position RMSE / '+('cm' if scale==100 else 'm'),ylim=(0,1.02))
 axes[0].set_ylabel('Cumulative probability');axes[2].legend(loc='lower right',fontsize=6.5);finish(fig,'final_cdf')
 fig,axes=plt.subplots(1,3,figsize=(7.4,2.7),layout='constrained')
 for kind,title,ax in zip(KINDS,TITLES,axes):
  rows=[r for r in data[kind] if r['training_seed'] in [None,17]];base=per_trajectory(rows,'IMM_calibrated');boxes=[]
  for method in ABL:
   vals=per_trajectory(rows,method);ids=sorted(set(vals)&set(base));boxes.append([vals[i]/base[i] for i in ids])
  bp=ax.boxplot(boxes,patch_artist=True,widths=.5,tick_labels=['Mix','Cov','Frame','Full'],showfliers=True)
  for patch,method in zip(bp['boxes'],ABL):patch.set(facecolor=COLORS[method],alpha=.45,edgecolor=COLORS[method])
  ax.axhline(1,color='#374151',ls='--',lw=1);ax.set(title=title,ylabel='RMSE / calibrated IMM',yscale='linear')
 finish(fig,'final_ablation')
 # Predetermined first holdout example, never selected by an error advantage.
 z=np.load(a.runs/'final_rml_seed17/example.npz');truth=z['truth'];obs=z['observation'];fig,axes=plt.subplots(2,1,figsize=(7.4,4.8),layout='constrained')
 axes[0].scatter(obs[:,1],obs[:,0],s=3,c='0.72',alpha=.35,label='Measurement');axes[0].plot(truth[:,1],truth[:,0],color='g',lw=1.5,label='Reference')
 for method in ['IMM_calibrated','IMM_KN']:axes[0].plot(z[method][:,1],z[method][:,0],c=COLORS[method],lw=1.3,ls='--' if method=='IMM_calibrated' else '-',label=LABELS[method])
 axes[0].set(xlabel='Longitudinal position / m',ylabel='Lateral position / m');axes[0].legend(ncols=4,fontsize=7)
 t=np.arange(len(truth))/30
 for method in ['IMM_calibrated','IMM_mismatch','IMM_KN']:
  e=np.linalg.norm(z[method][:,:2]-truth[:,:2],axis=1);axes[1].plot(t,e,c=COLORS[method],lw=.9,alpha=.85,label=LABELS[method])
 axes[1].set(xlabel='Time / s',ylabel='Position error / m');axes[1].legend(ncols=3);finish(fig,'final_rml_example')
 z=np.load(a.runs/'final_mujoco_seed17/example.npz');truth=z['truth'];obs=z['observation'];mode=z['mode'];t=np.arange(len(truth))*.1;fig=plt.figure(figsize=(8.4,6.0),layout='constrained');grid=fig.add_gridspec(3,2,width_ratios=[1.,1.3]);trajectory=fig.add_subplot(grid[:,0]);err=fig.add_subplot(grid[0,1]);prob=fig.add_subplot(grid[1,1]);cal=fig.add_subplot(grid[2,1]);trajectory.scatter(obs[:,0],obs[:,1],s=3,c='0.72',alpha=.35);trajectory.plot(truth[:,0],truth[:,2],c='g',lw=1.5,label='Reference')
 for method in ['IMM_calibrated','IMM_KN']:trajectory.plot(z[method][:,0],z[method][:,2],c=COLORS[method],lw=1.3,ls='--' if method=='IMM_calibrated' else '-',label=LABELS[method])
 trajectory.set(xlabel='X / m',ylabel='Y / m',title='(a) First holdout trajectory');trajectory.set_aspect('equal');trajectory.legend(fontsize=7)
 for method in ['Origin','IMM_calibrated','IMM_mismatch','IMM_KN']:
  e=np.sum((z[method][:,[0,2]]-truth[:,[0,2]])**2,axis=1);rolling=np.sqrt(np.convolve(np.pad(e,(9,0),mode='edge'),np.ones(10)/10,mode='valid'))*100;err.plot(t,rolling,c=COLORS[method],lw=1.1,label=LABELS[method])
 err.set(ylabel='Window RMSE / cm',title='(b) Trailing 1 s window',ylim=(0,max(float(max(line.get_ydata())) for line in err.lines)*1.35));err.legend(ncols=2,fontsize=6.5,loc='upper center')
 modecols=['b','g','tab:orange','tab:purple'];modenames=['CV','CT+','CT-','Damping']
 for ax,method,label in [(prob,'IMM_KN','(c) IMM-KN weights'),(cal,'IMM_calibrated','(d) Calibrated IMM weights')]:
  for k in range(len(mode)):
   if k==0 or mode[k]!=mode[k-1]:
    end=next((j for j in range(k+1,len(mode)) if mode[j]!=mode[k]),len(mode)-1);ax.axvspan(t[k],t[end],color=modecols[mode[k]],alpha=.12,lw=0)
  for j in range(4):ax.plot(t,z[method+'_probabilities'][:,j],c=modecols[j],lw=1,label=modenames[j])
  ax.set(ylim=(-.02,1.25),ylabel='Weight',title=label);ax.set_yticks([0,.5,1])
 prob.legend(ncols=4,fontsize=6,loc='upper center',frameon=False);cal.set_xlabel('Time / s');finish(fig,'final_mujoco_example')
 # All reported results are data-generated; source units are always meters.
 def cell(kind,method,ablation=False):
  r=summary[kind]['ablations' if ablation else 'methods'][method];scale=100 if kind=='mujoco' else 1;m=r['mean_rmse_position_m'];ci=r['trajectory_bootstrap_ci95_m']
  return '--' if m is None else f'{m*scale:.3f} [{ci[0]*scale:.3f}, {ci[1]*scale:.3f}]'
 for lang in ['en','zh']:
  tables=[]
  for name,methods,ablation in [('main_results',MAIN,False),('ablation_results',ABL,True)]:
   lines=['\\begin{tabular}{lccc}\\toprule','Method & CV/CT (m) & RML-7 (m) & MuJoCo (cm) \\\\ \\midrule']
   lines += [' & '.join([LABELS[method]]+[cell(kind,method,ablation) for kind in KINDS])+r' \\' for method in methods];lines += [('\\botrule' if lang=='en' else '\\bottomrule')+'\\end{tabular}'];(a.output/f'{name}_{lang}.tex').write_text('\n'.join(lines)+'\n')
 # Scalar values in abstracts and mode tables come from the same summary.
 macros=[]
 for prefix,method in [('Full','IMM_KN'),('Cal','IMM_calibrated')]:
  for kind,suffix in [('cvct','CVCT'),('rml','RML'),('mujoco','Robot')]:
   value=summary[kind]['methods'][method]['mean_rmse_position_m']*(100 if kind=='mujoco' else 1)
   macros.append('\\newcommand{\\'+prefix+suffix+'}{'+f'{value:.3f}'+'}')
 (a.output/'summary_values.tex').write_text('\n'.join(macros)+'\n')
 for lang in ['en','zh']:
  lines=['\\begin{tabular}{lcccc}\\toprule',r'Method & CV/CT BA (\%) & Brier & MuJoCo BA (\%) & Brier \\ \midrule']
  for method in ['IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_KN']:
   values=[]
   for kind in ['cvct','mujoco']:
    metrics=summary[kind]['methods'][method];values += [f"{metrics['mean_balanced_mode_accuracy']*100:.1f}",f"{metrics['mean_mode_brier']:.3f}"]
   lines.append(' & '.join([LABELS[method]]+values)+r' \\')
  lines.append(('\\botrule' if lang=='en' else '\\bottomrule')+'\\end{tabular}')
  (a.output/f'mode_results_{lang}.tex').write_text('\n'.join(lines)+'\n')
 if a.sync_manuscripts:
  for directory,lang in [('manuscript_springer','en'),('manuscript_zh','zh')]:
   destination=ROOT.parent/directory
   for table in ['main_results','ablation_results','mode_results']:
    shutil.copy2(a.output/f'{table}_{lang}.tex',destination/'tables'/f'{table}.tex')
   shutil.copy2(a.output/'summary_values.tex',destination/'tables/summary_values.tex')
   for name in ['final_cdf','final_ablation','final_rml_example','final_mujoco_example']:
    for ext in ['png','pdf']:shutil.copy2(a.output/f'{name}.{ext}',destination/'figures/final'/f'{name}.{ext}')
 print(json.dumps({k:{m:round(v['mean_rmse_position_m'],5) if v['mean_rmse_position_m'] is not None else None for m,v in s['methods'].items()} for k,s in summary.items()},indent=2))
if __name__=='__main__':main()
