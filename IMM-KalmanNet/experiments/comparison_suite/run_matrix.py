"""Run independent dataset/method/seed jobs, skipping completed stages safely."""
import argparse,concurrent.futures,os,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from training_objectives import SPLIT_OBJECTIVE_VERSION

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[17]);p.add_argument('--jobs',type=int,default=2);p.add_argument('--steps',type=int,default=1000);p.add_argument('--run-root',type=Path,default=ROOT/'runs');a=p.parse_args();os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';a.run_root.mkdir(parents=True,exist_ok=True)
    for d in ['cvct','rml','mujoco']:subprocess.run([sys.executable,str(ROOT/'run.py'),'select','--dataset',d],stdout=subprocess.DEVNULL,check=True)
    def job(args):
        d,m,s,lr=args;base=a.run_root if lr==.001 else a.run_root/'split_lr1e4';base.mkdir(exist_ok=True);out=base/f'{d}_{m}_seed{s}'
        if m=='split' and (out/'training.json').exists() and json.loads((out/'training.json').read_text()).get('training_objective')!=SPLIT_OBJECTIVE_VERSION:
            return dict(dataset=d,method=m,seed=s,status='obsolete position-only Split run; use a new --run-root',learning_rate=lr)
        for action,flag in [('train','COMPLETE'),('evaluate','EVALUATED')]:
            if (out/flag).exists():continue
            if action=='train' and (out/'FAILURE.json').exists() and (out/'weights.pt').exists():continue
            if action=='train' and out.exists():return dict(dataset=d,method=m,seed=s,status='incomplete pre-existing output; inspect or use a new seed/output root')
            with (base/f'{d}_{m}_seed{s}_{action}.log.txt').open('w') as log:
                r=subprocess.run([sys.executable,str(ROOT/'run.py'),action,'--dataset',d,'--method',m,'--seed',str(s),'--steps',str(a.steps),'--learning-rate',str(lr),'--output-root',str(base)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if r.returncode or not (out/flag).exists():
                if action=='train' and (out/'FAILURE.json').exists() and (out/'weights.pt').exists():continue
                return dict(dataset=d,method=m,seed=s,status=f'{action} failed; artifacts retained')
        return dict(dataset=d,method=m,seed=s,status='complete',training_aborted=(out/'FAILURE.json').exists(),learning_rate=lr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        statuses=list(pool.map(job,[(d,m,s,lr) for s in a.seeds for m in ['knet','split'] for lr in ([.001] if m=='knet' else [.001,.0001]) for d in ['cvct','rml','mujoco']]))
    (a.run_root/'matrix_status.json').write_text(json.dumps(statuses,indent=2)+'\n');print(json.dumps(statuses,indent=2));sys.exit(0 if all(s['status']=='complete' for s in statuses) else 1)
if __name__=='__main__':main()
