"""Freeze the lowest validation-RMSE checkpoint; test metrics never enter selection."""
import argparse,json,shutil,hashlib
from pathlib import Path
from common import ROOT
from training_objectives import SPLIT_OBJECTIVE_VERSION

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[17]);p.add_argument('--runs',type=Path,default=ROOT/'runs');a=p.parse_args();dest=a.runs/'selected';dest.mkdir(exist_ok=True);audit=[]
    for seed in a.seeds:
        for kind in ['cvct','rml','mujoco']:
            for method in ['knet','split']:
                name=f'{kind}_{method}_seed{seed}';candidates=[]
                for base in ([a.runs] if method=='knet' else [a.runs,a.runs/'split_lr1e4']):
                    folder=base/name
                    if not (folder/'weights.pt').exists():continue
                    info=json.loads((folder/'training.json').read_text())
                    if method=='split' and info.get('training_objective')!=SPLIT_OBJECTIVE_VERSION:continue
                    best=next(h['validation_rmse_m'] for h in info['history'] if h['step']==info['best_step']);candidates.append(dict(folder=str(folder.relative_to(a.runs)),validation_rmse_m=best,learning_rate=info.get('learning_rate',.001),training_aborted=(folder/'FAILURE.json').exists()))
                if not candidates:raise RuntimeError(f'No eligible finite validation checkpoint (Split needs full-state objective): {name}')
                best=min(candidates,key=lambda r:r['validation_rmse_m']);source=a.runs/best['folder'];target=dest/name
                if target.exists():
                    if hashlib.sha256((target/'weights.pt').read_bytes()).digest()!=hashlib.sha256((source/'weights.pt').read_bytes()).digest():raise FileExistsError(f'Frozen selection differs; use a new run root: {target}')
                else:shutil.copytree(source,target)
                audit.append(dict(name=name,candidates=candidates,selected=best,rule='minimum validation only; no test score read'))
    (dest/'checkpoint_selection.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
