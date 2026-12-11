"""Completed seed-matched CVCT validation comparison; no test data loaded."""
import csv,json,hashlib
import numpy as np
from pathlib import Path
from common import RUN,SUITE,HERE,dump


def main():
 rows=[]
 old=SUITE/'runs/exp1_cvct_development_20261211'
 oldshort=json.loads((old/'validation_original.json').read_text())['rows']
 # Full-sequence original metrics are independently checked against their scalar prefixes.
 oldfull=__import__('pathlib').Path(__file__).resolve().parent.parent/'structured_imm/reports/all_method_validation_20261211'
 for seed in [17,29,41]:
  sources=[('Original_IMMKN',oldfull/f'Full_window10_seed{seed}.json'),('Structured_IMMKN',SUITE/f'runs/exp1_cvct_structured_v1_20261211/joint_seed{seed}/full_validation.json'),('EnsKNets_CVCT_2model',RUN/f'seed{seed}/full_validation.json')]
  for name,p in sources:
   d=json.loads(p.read_text());rows.append(dict(method=name,seed=seed,prefix600_rmse_m=d['mean_rmse_600_m'],full2500_rmse_m=d['mean_rmse_2500_m']))
 summary=[]
 for name in ['Original_IMMKN','Structured_IMMKN','EnsKNets_CVCT_2model']:
  values=[r for r in rows if r['method']==name];s=dict(method=name,seeds=[r['seed'] for r in values])
  for field in ['prefix600_rmse_m','full2500_rmse_m']:
   v=[r[field] for r in values];s[field+'_mean']=float(np.mean(v));s[field+'_seed_sd']=float(np.std(v,ddof=1))
  summary.append(s)
 dump(RUN/'comparison.json',dict(scope='same data/priors/initialization development validation, NOT compute-matched test ranking',rows=rows,summary=summary,test_evaluated=False,
    parameter_counts=dict(Original_IMMKN=316028,Structured_IMMKN=15704,EnsKNets_CVCT_2model=973050),
    comparison_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    caveats=['Original uses internal-head teacher selection, others position-error selection.','Ens has two expert pretraining stages plus fusion; total budgets differ.','Ens consumes training true-mode labels as auxiliary supervision.','Paper three-model radar reproduction is separate; no comparison of raw cross-dataset RMSE.']))
 with (RUN/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 import sys,matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 sys.path.insert(0,str(HERE.parent/'exp1'))
 from plot_training import style,grid
 style();fig,axes=plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
 for ax,field,title,base in zip(axes,['prefix600_rmse_m','full2500_rmse_m'],['验证前600帧','完整2500帧验证'],[10.263355701896817,10.338167283342468]):
  for i,(r,c) in enumerate(zip(summary,['#C84B31','#0F4C81','#0D9488'])):
   ax.errorbar(r[field+'_mean'],i,xerr=r[field+'_seed_sd'],fmt='o',color=c,capsize=4,linewidth=1.6)
  ax.axvline(base,linestyle='--',color='#9CA3AF',linewidth=1);ax.set_yticks(range(3),['原六头 IMM-KN','结构化 IMM-KN','EnsKNets 两模型适配']);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('位置 RMSE / m');grid(ax)
 fig.suptitle('同数据开发验证 · 三训练种子均值±标准差 · 训练预算不同',fontsize=10)
 for ext in ['png','pdf']:fig.savefig(RUN/f'comparison.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
 print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
