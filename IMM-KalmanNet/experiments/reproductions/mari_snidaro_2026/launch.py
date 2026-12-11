"""Pilot then published-size training; existing IMM-KN queue remains untouched."""
import argparse,os,json,subprocess,sys,time
from pathlib import Path
from run import dump
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--profiles',nargs='+',choices=['pilot','paper_settings'],default=['pilot','paper_settings']);p.add_argument('--seed',type=int,default=17);a=p.parse_args()
    root=HERE/'runs'/f'queue_seed{a.seed}_20261211';root.mkdir(parents=True,exist_ok=False)
    state=dict(pid=os.getpid(),phase='running',jobs=[dict(profile=p,status='queued') for p in a.profiles]);dump(root/'status.json',state)
    for job in state['jobs']:
        name=job['profile'];out=HERE/'runs'/f'{name}_paper_positive_nis_seed{a.seed}_20261211';job.update(status='running',run=str(out));dump(root/'status.json',state)
        with (root/f'{name}.log.txt').open('w') as log:
            child=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--profile',name,'--seed',str(a.seed),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            job['pid']=child.pid;dump(root/'status.json',state)
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    with (root/'plot.log.txt').open('a') as f:subprocess.run([sys.executable,str(HERE/'plot.py'),str(out)],stdout=f,stderr=subprocess.STDOUT)
        if code or not (out/'COMPLETE').exists():
            job.update(status='failed',exit_code=code);state['phase']='failed; later stages not started';dump(root/'status.json',state);raise SystemExit(1)
        job['status']='complete';dump(root/'status.json',state)
        if name=='paper_settings':
            for argv in [[],['--split','ood'],['--pd','1.0','--range-std','50','--angle-std-deg','.5'],['--pd','.8','--range-std','50','--angle-std-deg','.5']]:
                with (root/f'evaluation_{len(argv)}_{argv[1] if argv else "nominal"}.log.txt').open('w') as f:
                    code=subprocess.run([sys.executable,str(HERE/'evaluate.py'),str(out),*argv],stdout=f,stderr=subprocess.STDOUT).returncode
                if code:job['evaluation']='failed';dump(root/'status.json',state);raise SystemExit(code)
            job['evaluation']='nominal, OOD, paired missing measurement complete'
    state['phase']='complete';dump(root/'status.json',state)


if __name__=='__main__':main()
