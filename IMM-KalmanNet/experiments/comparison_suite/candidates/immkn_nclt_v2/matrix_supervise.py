"""Persistent bounded-concurrency NCLT supervisor and read-only status CLI."""
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def status(out):
    data=json.loads((out/'STATUS.json').read_text());print('NCLT six-method matrix:',data['phase'])
    for j in data['jobs']:
        detail=''
        f=out/j['id']/'status.json'
        if f.exists():
            v=json.loads(f.read_text());detail='; '+str(v)
        print(' ',j['id'],j['state']+detail)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['start','status']);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.output=a.output.resolve()
    if a.action=='status':status(a.output);return
    a.output.mkdir(parents=True,exist_ok=False)
    config=dict(seeds=[17,29,41],neural_methods=['knet','split','immkn'],classical=['calibrated','adaptive','mismatch'],updates_cap=3000,min_updates=600,patience=6,eval_every=100,relative_improvement=.001,distill_per_head=1200,frames=64,burn_in=8,batch=8,teacher_frames=256,validation='full 2 dates',conditions=['gps','gps_outage10','gps_outage20','gps_outage30','rtk_sensitivity'],threads_per_worker=1,workers=a.workers,device='CPU, avoid competing with running robot inference',paper_modified=False)
    dump(a.output/'CONFIG.json',config)
    files=list(Path(__file__).parent.glob('*.py'))+[ROOT/'adapters/official.py',ROOT/'vendor/KalmanNet_TSP/KNet/KalmanNet_nn.py',ROOT/'vendor/Split-KalmanNet/GSSFiltering/dnn.py',ROOT/'vendor/Split-KalmanNet/config.ini',ROOT/'candidates/immkn_persist_v1/model.py',ROOT/'candidates/immkn_distill_ft_v1/model.py']
    for f in files:
        dest=a.output/'source_snapshot'/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    dump(a.output/'SOURCE_SHA256.json',{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    jobs=[]
    for seed in config['seeds']:
        for m in config['neural_methods']:
            jobid=f'{m}_seed{seed}';cmd=[sys.executable,'-u','-m','candidates.immkn_nclt_v2.matrix_train','--method',m,'--seed',str(seed),'--output',str(a.output/jobid)]
            jobs.append(dict(id=jobid,cmd=cmd,state='queued'))
    # Deterministic controls run once; the expensive training starts immediately.
    jobs.append(dict(id='classical',cmd=[sys.executable,'-u','-m','candidates.immkn_nclt_v2.matrix_classical','--output',str(a.output/'classical')],state='queued'))
    state=dict(phase='running',pid=os.getpid(),started=datetime.datetime.now().isoformat(),jobs=jobs);running={}
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    while True:
        for ident,(proc,stream,j) in list(running.items()):
            code=proc.poll()
            if code is not None:
                stream.close();j.update(state='complete' if code==0 and (a.output/ident/'COMPLETE').exists() else 'failed',returncode=code,finished=datetime.datetime.now().isoformat());del running[ident]
        for j in jobs:
            if len(running)>=a.workers:break
            if j['state']!='queued':continue
            logs=a.output/'logs';logs.mkdir(exist_ok=True);stream=(logs/(j['id']+'.log')).open('w')
            proc=subprocess.Popen(['nice','-n','10']+j['cmd'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            j.update(state='running',pid=proc.pid,started=datetime.datetime.now().isoformat());running[j['id']]=(proc,stream,j)
        dump(a.output/'STATUS.json',state)
        if not running and not any(j['state']=='queued' for j in jobs):break
        time.sleep(5)
    state.update(phase='completed_with_failures' if any(j['state']=='failed' for j in jobs) else 'complete',finished=datetime.datetime.now().isoformat());dump(a.output/'STATUS.json',state)
    # Always report completed/failed jobs; no shutdown, publication or automatic git push.
    subprocess.run([sys.executable,'-m','candidates.immkn_nclt_v2.matrix_report',str(a.output)],cwd=ROOT,env=env,check=True)
    print('FINISHED',state['phase'],flush=True)

if __name__=='__main__':main()
