"""Sequential GPU development queue, preserving all previous runs."""
import os,sys,json,time,subprocess,hashlib
from common import HERE,SUITE,RUN,CACHE,CONFIG,dump


def main():
    if not CACHE.is_file():raise FileNotFoundError(f'Build the shared Exp1 cache first: {CACHE}')
    RUN.mkdir(exist_ok=False);logs=RUN/'logs';logs.mkdir();start=time.time()
    dump(RUN/'config.json',CONFIG)
    files=list(HERE.glob('*.py'))+list((SUITE/'candidates/structured_imm').glob('*.py'))+[HERE/'config.json']
    dump(RUN/'source.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE).decode().strip(),
        sha256={str(p.relative_to(HERE.parents[3])):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest()))
    jobs=[dict(name=f'{m}_seed{s}',method=m,seed=s,status='queued') for s in CONFIG['seeds'] for m in CONFIG['methods']]
    state=dict(family='structured_imm',supervisor_pid=os.getpid(),phase='GPU training and validation',jobs=jobs,test_evaluated=False)
    dump(RUN/'status.json',state)
    def plot():
        with (logs/'plot.log.txt').open('a') as f:
            subprocess.run([sys.executable,str(HERE/'plot.py'),str(RUN)],stdout=f,stderr=subprocess.STDOUT,check=False)
    for job in jobs:
        name=f"{job['method']}_seed{job['seed']}";out=RUN/name
        with (logs/f'{name}.log.txt').open('w') as f:
            p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--method',job['method'],'--seed',str(job['seed'])],stdout=f,stderr=subprocess.STDOUT)
            job.update(status='running',pid=p.pid);dump(RUN/'status.json',state)
            while True:
                try:code=p.wait(timeout=30);break
                except subprocess.TimeoutExpired:plot()
        success=code==0 and (out/'COMPLETE').exists();job.update(status='validating' if success else 'failed',exit_code=code);dump(RUN/'status.json',state)
        if success:
            with (logs/f'{name}_validation.log.txt').open('w') as f:
                code=subprocess.run([sys.executable,str(HERE/'validate.py'),str(out)],stdout=f,stderr=subprocess.STDOUT).returncode
            job.update(status='complete' if code==0 and (out/'VALIDATED').exists() else 'validation_failed',validation_exit_code=code)
        dump(RUN/'status.json',state);plot()
    state.update(phase='complete' if all(j['status']=='complete' for j in jobs) else 'completed with failures',seconds=time.time()-start);dump(RUN/'status.json',state)


if __name__=='__main__':main()
