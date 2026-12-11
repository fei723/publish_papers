"""Completed seed-matched CVCT validation comparison; no test data loaded."""
import csv,json
import numpy as np
from common import RUN,SUITE,dump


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
    caveats=['Original uses internal-head teacher selection, others position-error selection.','Ens has two expert pretraining stages plus fusion; total budgets differ.','Ens consumes training true-mode labels as auxiliary supervision.','Paper three-model radar reproduction is separate; no comparison of raw cross-dataset RMSE.']))
 with (RUN/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
