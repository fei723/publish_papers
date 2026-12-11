"""No torch required: read durable training progress."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
cfg=json.loads((HERE/'config.json').read_text());run=HERE.parents[1]/'comparison_suite/runs'/cfg['experiment']
p=run/'status.json'
if not p.exists():print('Not started:',run)
else:
    s=json.loads(p.read_text());print(run.name,':',s['phase'])
    for j in s['jobs']:
        name=f"{j['method']}_seed{j['seed']}";q=run/name/'training.json';suffix=''
        if q.exists():
            d=json.loads(q.read_text());best=next(r for r in d['history'] if r['step']==d['best_step'])
            suffix=f"; step={d['completed_updates']}; best_val={best['validation_rmse_m']:.5f}@{d['best_step']}"
        f=run/name/'FAILURE.json'
        if f.exists():suffix+='; '+json.loads(f.read_text())['reason']
        print(f"  {name}: {j['status']}{suffix}")
    print('Training complete does not establish convergence or benefit. Test has not been evaluated.')
