"""Replot the audited RML runs without rerunning filters or scaling errors."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'Origin':'#6B7280','IMM-KFW':'#C84B31','IMM-KN':'#0F4C81'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--figures',type=Path,required=True);a=p.parse_args();a.figures.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
 d=json.loads((a.run/'metrics.json').read_text());rows=d['per_trajectory'];ids=sorted(set(r['vehicle_id'] for r in rows));idx={(r['vehicle_id'],r['method']):r for r in rows};vals={m:np.array([idx[i,m]['rmse_position_m'] for i in ids]) for m in COLORS}
 def finish(fig,name):
  for ax in fig.axes:ax.grid(color='#E5E7EB',ls='--',lw=.6);ax.set_axisbelow(True)
  for ext in ['png','pdf']:fig.savefig(a.figures/f'{name}.{ext}',dpi=300,bbox_inches='tight')
  plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
 for m,v in vals.items():ax[0].step(np.sort(v),np.arange(1,len(v)+1)/len(v),where='post',color=COLORS[m],label=m,lw=1.5)
 ax[0].set(xlabel='Position RMSE / m',ylabel='Cumulative probability',ylim=(0,1.03));ax[0].legend()
 lim=max(vals['IMM-KFW'].max(),vals['IMM-KN'].max())*1.05
 ax[1].plot([0,lim],[0,lim],ls='--',c='#6B7280',lw=1);ax[1].scatter(vals['IMM-KFW'],vals['IMM-KN'],c=COLORS['IMM-KN'],s=15);ax[1].set(xlim=(0,lim),ylim=(0,lim),xlabel='IMM-KFW position RMSE / m',ylabel='IMM-KN position RMSE / m');ax[1].set_aspect('equal')
 win=int(np.sum(vals['IMM-KN']<vals['IMM-KFW']));ax[1].text(.04,.96,f'IMM-KN lower error: {win}/{len(ids)}',transform=ax[1].transAxes,va='top')
 finish(fig,'fig10')
 gain=vals['IMM-KFW']-vals['IMM-KN'];vi=int(np.argmin(abs(gain-np.median(gain))));vid=ids[vi]
 with np.load(a.run/'raw_estimates.npz') as raw:z={k:raw[f'{k}_{vid}'] for k in ['X','Y','X_kf','X_kn']}
 truth=z['X'][:2]; estimates={'Origin':z['Y'][:2],'IMM-KFW':z['X_kf'][:2],'IMM-KN':z['X_kn'][:2]}
 fig,axes=plt.subplots(2,1,figsize=(7.2,4),layout='constrained');peak=int(np.argmax(np.linalg.norm(estimates['IMM-KFW']-truth,axis=0)));lo=max(0,peak-60);hi=min(truth.shape[1],peak+61)
 for ai,ax in enumerate(axes):
  sl=slice(None) if ai==0 else slice(lo,hi)
  ax.plot(truth[1,sl],truth[0,sl],c='#0D9488',lw=1.3,label='Reference')
  for m,v in estimates.items():ax.plot(v[1,sl],v[0,sl],c=COLORS[m],lw=.7 if m=='Origin' else 1.2,alpha=.35 if m=='Origin' else 1,label=m,ls=':' if m=='IMM-KFW' else '-')
  ax.set(ylabel='Lateral position / m')
 axes[0].legend(ncols=4);axes[1].set_xlabel('Longitudinal position / m');finish(fig,'fig11')
 fig,ax=plt.subplots(figsize=(7.2,2.7),layout='constrained');t=np.arange(truth.shape[1])/30.;win=15
 for m,v in estimates.items():
  e=np.linalg.norm(v-truth,axis=0);sm=np.convolve(np.pad(e,win//2,mode='edge'),np.ones(win)/win,mode='valid')[:len(e)]
  ax.plot(t,e,c=COLORS[m],alpha=.13,lw=.5);ax.plot(t,sm,c=COLORS[m],label=m,lw=1.4)
 ax.set(xlabel='Time / s',ylabel='Position error / m');ax.legend(ncols=3);finish(fig,'fig12')
 (a.figures/'rml_figure_provenance.json').write_text(json.dumps(dict(vehicle_id=vid,selection='median paired RMSE difference among all 50 vehicles',smoothing='15-frame centered moving average for display only; metrics unsmoothed',seed=0),indent=2))
 print('Figures generated; median-difference example vehicle',vid)
if __name__=='__main__':main()
