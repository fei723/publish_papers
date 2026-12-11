"""Durable CV/CT development queue. status.json is updated after every stage."""
import concurrent.futures,os,subprocess,sys,time,hashlib,fcntl
from pathlib import Path
from common import RUN,CONFIG,dump
ROOT=Path(__file__).resolve().parent


def main():
    RUN.mkdir(parents=True,exist_ok=True);guard=(RUN/'.supervisor.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);logdir=RUN/'logs';logdir.mkdir(exist_ok=True);start=time.time()
    dump(RUN/'config.json',CONFIG);dump(RUN/'source.json',{'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file()}});state={'supervisor_pid':os.getpid(),'started_unix':start,'phase':'prepare shared train/validation cache','test_evaluated':False,'jobs':[]};dump(RUN/'status.json',state)
    if CONFIG.get('reuse_cache_from'):
        original=RUN.parent/CONFIG['reuse_cache_from']/'training_cache.pt'
        if not original.is_file():raise FileNotFoundError(original)
        os.link(original,RUN/'training_cache.pt');state['cache_reused_from']=str(original);dump(RUN/'status.json',state)
    else:
        with (logdir/'cache.log.txt').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/'build_cache.py')],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT);state['cache_pid']=p.pid;dump(RUN/'status.json',state);code=p.wait()
        if code:state.update(phase='cache failed',exit_code=code);dump(RUN/'status.json',state);raise SystemExit(code)
    jobs=[]
    for seed in CONFIG['training_seeds']:
        for w in ([10,1] if CONFIG.get('queue_original',True) else []):jobs.append(dict(name=f'original_window{w}_seed{seed}',args=['train_original.py','--seed',str(seed),'--window',str(w)]))
    for seed in CONFIG['training_seeds']:
        for method in CONFIG.get('queue_official_methods',['knet','split']):jobs.append(dict(name=f'{method}_seed{seed}',args=['train_official.py','--seed',str(seed),'--method',method]))
    state['phase']='GPU training and validation';state['jobs']=[dict(name=j['name'],status='queued') for j in jobs];dump(RUN/'status.json',state)
    import threading
    lock=threading.Lock()
    def run(item):
        i,j=item
        with (logdir/f'{j["name"]}.log.txt').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/j['args'][0]),*j['args'][1:]],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            with lock:state['jobs'][i].update(status='running',pid=p.pid);dump(RUN/'status.json',state)
            code=p.wait()
        success=code==0 and (RUN/j['name']/'COMPLETE').exists()
        with lock:state['jobs'][i].update(status='complete' if success else 'failed',exit_code=code);dump(RUN/'status.json',state)
        print(j['name'],state['jobs'][i]['status'],flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG['jobs']) as pool:list(pool.map(run,enumerate(jobs)))
    state.update(phase='complete' if all(j['status']=='complete' for j in state['jobs']) else 'completed with failures',seconds=time.time()-start);dump(RUN/'status.json',state)
if __name__=='__main__':main()
