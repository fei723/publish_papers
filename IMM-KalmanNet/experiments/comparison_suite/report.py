"""Pilot-only quantitative summary, independent-trajectory violin and error time series."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT
NAMES={'ensknets':'EnsKNets','knet':'KalmanNet','split':'Split-KalmanNet','Joint_QR':'Joint-QR IMM','IMM_calibrated':'Calibrated IMM','IMM_adaptive':'Adaptive IMM','IMM_mismatch':'Mismatched IMM'}
COLORS={'ensknets':'#76532E','knet':'#C84B31','split':'#2A9D8F','Joint_QR':'#0F4C81','IMM_calibrated':'#CA933E','IMM_adaptive':'#8973A8','IMM_mismatch':'#8A8D93'}

def group(rows,method=None,official=False):
    values=defaultdict(list);failed=0
    for r in rows:
        if method is not None and r['method']!=method:continue
        bad=(r.get('failure') is not None) if official else r.get('failed',False)
        if bad:failed+=1;continue
        score=r['metrics']['rmse_position_m'] if official else r['rmse_position_m'];key=r['trajectory_index'] if official else r['trajectory'];values[key].append(score)
    return np.array([np.mean(v) for v in values.values()]),failed

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=ROOT/'runs');p.add_argument('--candidate-root',type=Path);p.add_argument('--candidate-label',default='Joint-QR IMM');p.add_argument('--output',type=Path,default=ROOT/'reports/pilot_20261211');a=p.parse_args();NAMES['Joint_QR']=a.candidate_label;a.output.mkdir(parents=True,exist_ok=True);summary=[];allvalues={};plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    for dataset in ['cvct','rml','mujoco']:
        values={};classical=a.runs/f'classical/{dataset}/evaluation.json';old=json.loads((classical if classical.exists() else ROOT/f'inputs/previous/runs/final_{dataset}_seed17/evaluation.json').read_text())['runs'];ref=json.loads((ROOT/f'references/joint_qr/evaluation/{dataset}_seed17/evaluation.json').read_text())['runs']
        for method in ['IMM_calibrated','IMM_adaptive','IMM_mismatch','Joint_QR','knet','split','ensknets']:
            isofficial=method in ['knet','split','ensknets'];file=a.runs/f'{dataset}_{method}_seed17/evaluation.json'
            if isofficial and not file.exists():continue
            raw=json.loads(file.read_text())['rows'] if isofficial else ref if method=='Joint_QR' else old
            candidate=(a.candidate_root is not None and method=='Joint_QR')
            if candidate:
                custom=json.loads((a.candidate_root/dataset/'evaluation.json').read_text())
                if custom.get('smoke_only'):raise ValueError('Smoke result cannot enter a complete comparison figure')
                raw=custom['rows']
            v,fail=group(raw,None if isofficial or candidate else method,isofficial or candidate);values[method]=v
            rng=np.random.default_rng(1701);ci=np.quantile(np.mean(rng.choice(v,(2000,len(v)),replace=True),axis=1),[.025,.975]).tolist() if len(v) else [None,None]
            summary.append(dict(dataset=dataset,method=NAMES[method],training_seed=17,independent_successful_trajectories=len(v),failed_trials=fail,mean_position_rmse_m=float(v.mean()) if len(v) else None,trajectory_bootstrap_ci95_m=ci,phase='single-seed integration pilot'))
        allvalues[dataset]=values
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.output/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    for ax,(dataset,values) in zip(axes,allvalues.items()):
        methods=list(values)
        for j,method in enumerate(methods):
            v=values[method]
            if not len(v):
                ax.text(j+1,.5,'Failed',ha='center',transform=ax.get_xaxis_transform());continue
            vi=ax.violinplot(v,positions=[j+1],widths=.75,showextrema=False)
            for body in vi['bodies']:body.set_facecolor(COLORS[method]);body.set_edgecolor(COLORS[method]);body.set_alpha(.35)
            ax.boxplot(v,positions=[j+1],widths=.17,showfliers=False,medianprops=dict(color=COLORS[method],linewidth=1.6),whiskerprops=dict(color=COLORS[method]),capprops=dict(color=COLORS[method]))
            ax.scatter([j+1],[v.mean()],color=COLORS[method],s=20,marker='D',zorder=5)
        ax.set_xticks(range(1,len(methods)+1),[NAMES[m] for m in methods],rotation=35,ha='right');ax.set_title(dataset.upper());ax.set_ylabel('Planar position RMSE / m');ax.grid(axis='y',color='#E5E7EB',ls='--',lw=.6);ax.set_axisbelow(True)
    for ext in ['png','pdf']:fig.savefig(a.output/f'pilot_rmse_distribution.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3),constrained_layout=True)
    for ax,kind in zip(axes,['cvct','rml','mujoco']):
        for method in ['knet','split','ensknets']:
            f=a.runs/f'{kind}_{method}_seed17/example.npz'
            if not f.exists():continue
            z=np.load(f);pos=z['position'];err=np.linalg.norm(z['estimate'][:,pos]-z['truth'][:,pos],axis=1);ax.plot(np.arange(2,len(err)),err[2:],label=NAMES[method],color=COLORS[method],lw=1,alpha=.8)
        z=np.load(a.candidate_root/kind/'example.npz' if a.candidate_root else ROOT/f'references/joint_qr/evaluation/{kind}_seed17/example.npz');pos=[0,1] if kind=='rml' else [0,2];err=np.linalg.norm(z['estimate' if a.candidate_root else 'Joint_QR'][:,pos]-z['truth'][:,pos],axis=1);ax.plot(np.arange(2,len(err)),err[2:],label=NAMES['Joint_QR'],color=COLORS['Joint_QR'],lw=1.3);ax.set_title(kind.upper());ax.set_xlabel('Sample index');ax.set_ylabel('Planar position error / m');ax.grid(color='#E5E7EB',ls='--',lw=.6);ax.legend(frameon=False)
    for ext in ['png','pdf']:fig.savefig(a.output/f'pilot_official_error_series.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
