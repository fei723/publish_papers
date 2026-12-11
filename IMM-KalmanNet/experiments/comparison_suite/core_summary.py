"""Aggregate completed core runs without mixing splits, sensors or smoke scores."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-smoke',action='store_true')
    a=p.parse_args();rows=[];groups=defaultdict(list)
    for file in sorted(a.runs.rglob('evaluation.json')):
        source=file.parent
        if not (source/'COMPLETE').exists():
            continue
        protocol=json.loads((source/'protocol.json').read_text())
        if protocol.get('architecture_version')!='task_adaptation_v1':
            continue
        if protocol.get('smoke') and not a.allow_smoke:
            continue
        result=json.loads(file.read_text());condition=source.name
        row=dict(dataset=protocol['dataset'],method=protocol['method'],seed=protocol['seed'],condition=condition,
            sensor=protocol['source'].get('sensor','semi_synthetic'),smoke=protocol['smoke'],
            failed=result['failed'],position_rmse_m=result['group_balanced_position_rmse_m'],velocity_rmse_m_s=result['group_balanced_velocity_rmse_m_s'],
            trajectories=len(set(r['trajectory'] for r in result['rows'])),recordings=len(set(r['group'] for r in result['rows'])),trials=len(result['rows']))
        rows.append(row);groups[(row['dataset'],row['method'],condition,row['smoke'])].append(row)
    if not rows:
        raise ValueError('No completed compatible evaluations; smoke results are excluded by default')
    summary=[]
    for (dataset,method,condition,smoke),entries in groups.items():
        valid=[r['position_rmse_m'] for r in entries if r['position_rmse_m'] is not None]
        bad=sum(r['failed'] for r in entries)
        summary.append(dict(dataset=dataset,method=method,condition=condition,smoke=smoke,seeds=[r['seed'] for r in entries],failed_trials=bad,
            position_mean_m=None if bad or len(valid)!=len(entries) else float(np.mean(valid)),position_seed_sd_m=None if bad or len(valid)<2 else float(np.std(valid,ddof=1))))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,data in [('per_seed',rows),('summary',summary)]:
        (a.output/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
        with (a.output/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print(a.output)


if __name__=='__main__':
    main()
