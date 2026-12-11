"""Read development progress without importing PyTorch or changing any run."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]/'comparison_suite/runs'
for folder in sorted(root.glob('exp1_cvct_development*')):
    path=folder/'status.json'
    if not path.exists():continue
    data=json.loads(path.read_text());print(folder.name,':',data['phase'])
    for job in data['jobs']:
        message=f"  {job['name']}: {job['status']}"
        training=folder/job['name']/'training.json'
        if training.exists():
            info=json.loads(training.read_text())
            if isinstance(info.get('history'),list) and info['history']:
                last=info['history'][-1];message+=f"; step={last['step']}, val={last.get('validation_position_rmse_m')}"
            elif 'finished_heads' in info:message+=f"; heads={len(info['finished_heads'])}"
        print(message)
