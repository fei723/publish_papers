"""Persistent matched-data EnsKNets seed queue; does not overwrite any prior run."""
import hashlib,json,os,subprocess,sys,time
from common import HERE,RUN,CACHE,CONFIG,dump


def main():
    RUN.mkdir(parents=True,exist_ok=False);(RUN/'logs').mkdir();started=time.time()
    dump(RUN/'config.json',CONFIG);dump(RUN/'source.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE).decode().strip(),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},paper_reference_model_sha256=hashlib.sha256((HERE.parents[1]/'reproductions/mari_snidaro_2026/model.py').read_bytes()).hexdigest(),cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest()))
    state=dict(pid=os.getpid(),phase='training',test_evaluated=False,jobs=[dict(name=f'seed{s}',seed=s,status='queued') for s in CONFIG['seeds']]);dump(RUN/'status.json',state)
    for job in state['jobs']:
        with (RUN/'logs'/f"seed{job['seed']}.log.txt").open('w') as log:
            child=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--seed',str(job['seed'])],stdout=log,stderr=subprocess.STDOUT)
            job.update(status='running',pid=child.pid);dump(RUN/'status.json',state)
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    with (RUN/'logs/plot.log.txt').open('a') as f:subprocess.run([sys.executable,str(HERE/'plot.py')],stdout=f,stderr=subprocess.STDOUT)
        job.update(status='complete' if code==0 and (RUN/f"seed{job['seed']}"/'COMPLETE').exists() else 'failed',exit_code=code);dump(RUN/'status.json',state)
    state.update(phase='complete' if all(j['status']=='complete' for j in state['jobs']) else 'completed with failures',seconds=time.time()-started);dump(RUN/'status.json',state)
    with (RUN/'logs/plot.log.txt').open('a') as f:subprocess.run([sys.executable,str(HERE/'plot.py')],stdout=f,stderr=subprocess.STDOUT)
    if state['phase']=='complete':
        with (RUN/'logs/comparison.log.txt').open('w') as log:
            code=subprocess.run([sys.executable,str(HERE/'compare.py')],stdout=log,stderr=subprocess.STDOUT).returncode
        state['comparison']='complete' if code==0 else 'failed';dump(RUN/'status.json',state)


if __name__=='__main__':main()
