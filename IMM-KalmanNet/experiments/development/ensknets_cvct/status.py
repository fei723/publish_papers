"""No torch needed."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;cfg=json.loads((HERE/'config.json').read_text());RUN=HERE.parents[1]/'comparison_suite/runs'/cfg['experiment']
p=RUN/'status.json'
if not p.exists():print('Not started:',RUN)
else:
 d=json.loads(p.read_text());print(RUN.name,d['phase'])
 for j in d['jobs']:
  out=RUN/f"seed{j['seed']}";print('seed',j['seed'],j['status'])
  for label in ['expert0','expert1','fusion']:
   q=out/'training.json' if label=='fusion' else out/label/'training.json'
   if q.exists():
    t=json.loads(q.read_text());h=t['history'];best=min(h,key=lambda x:x['validation_rmse_m']);print(' ',label,'step',h[-1]['step'],'best',best['validation_rmse_m'],'at',best['step'],'finished',t['finished'])
  q=out/'FAILURE.json'
  if q.exists():print(q.read_text())
 print('Validation-only development, not a test ranking.')
