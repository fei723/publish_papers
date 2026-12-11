"""Read progress, separating process completion from validation quality."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'comparison_suite/runs'
CURRENT=json.loads((HERE/'config.json').read_text())['experiment']


def describe(folder,job):
    name=job['name'];status=job['status'];training=folder/name/'training.json';failure=folder/name/'FAILURE.json';details=[]
    if training.exists():
        info=json.loads(training.read_text());history=info.get('history')
        if isinstance(history,list) and history:
            last=history[-1];field='validation_position_rmse_m' if 'validation_position_rmse_m' in history[-1] else 'validation_rmse_m';finite=[row for row in history if row.get(field) is not None]
            details.append(f"last_checked_step={last['step']}")
            value=last.get(field);details.append(f"latest_val={value:.6g}" if value is not None else 'latest_val=nonfinite')
            if finite:
                best=min(finite,key=lambda row:row[field]);details.append(f"best_val={best[field]:.6g}@{best['step']}")
            else:details.append('best_val=none')
            if status=='complete':status='training_finished' if value is not None else 'training_finished/validation_nonfinite'
            details.append('convergence=not_reviewed')
        elif 'finished_heads' in info:
            details.append(f"heads={len(info['finished_heads'])}")
            if status=='complete':status='head_training_finished'
    if failure.exists():
        info=json.loads(failure.read_text());details.append(f"failure_step={info.get('step','n/a')}");details.append(f"reason={info['reason']}")
    return f"  {name}: {status}"+('; '+'; '.join(details) if details else '')


if __name__=='__main__':
    for folder in sorted(ROOT.glob('exp1_cvct_*')):
        path=folder/'status.json'
        if not path.exists():continue
        data=json.loads(path.read_text());label='separate structured candidate' if data.get('family')=='structured_imm' else 'current' if folder.name==CURRENT else 'historical attempt'
        print(folder.name,':',data['phase'],f'[{label}]')
        for job in data['jobs']:print(describe(folder,job))
    print('Validation nonfinite means NaN/Inf, not missing validation. Training finished is not convergence or paper acceptance.')
