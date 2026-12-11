"""Persistent full comparison: convergence -> held-out evaluation -> GitHub -> poweroff."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;EXPERIMENTS=HERE.parents[1];SUITE=EXPERIMENTS/'comparison_suite';REPO=EXPERIMENTS.parents[1]
sys.path.insert(0,str(SUITE))
from tasks.core_matrix.runner import dump,source_hashes
from visualize import training_figures,results
CONFIG=json.loads((HERE/'config.json').read_text())


def command(args,cwd=REPO,timeout=None):
    return subprocess.run(args,cwd=cwd,check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout).stdout


def push_verified(branch):
    last=None
    for attempt in range(3):
        try:
            command(['git','push','cloud',f'HEAD:{branch}'],timeout=600)
            tip=command(['git','ls-remote','cloud',f'refs/heads/{branch}'],timeout=120).split()[0]
            local=command(['git','rev-parse','HEAD']).strip()
            if tip!=local:raise RuntimeError('Remote tip differs after push')
            return local
        except Exception as e:
            last=e
            if attempt<2:time.sleep(20)
    raise RuntimeError('GitHub push could not be verified: '+repr(last))


def upload_archive(root,complete):
    stamp=time.strftime('%Y%m%d_%H%M%S')
    release=SUITE/'releases'/f'core_full_{"complete" if complete else "partial"}_{stamp}'
    release.mkdir(parents=True,exist_ok=False)
    copyfiles=[]
    for pattern in ('training/**/weights.pt','training/**/training.json','training/**/loss.jsonl','training/**/protocol.json','training/**/convergence.json','training/**/single_model_selection.json','training/**/FAILURE.json',
                    'evaluation/**/evaluation.json','evaluation/**/protocol.json','evaluation/**/example.npz','figures/**/*','summary/**/*'):
        for source in root.glob(pattern):
            if source.is_file():copyfiles.append(source)
    copyfiles += [root/'status.json',root/'config.json',root/'source.json']
    for source in set(copyfiles):
        if not source.exists():continue
        if source.stat().st_size>90*1024*1024:raise RuntimeError('Oversized Git artifact: '+str(source))
        dest=release/source.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    archived_status=json.loads((root/'status.json').read_text())
    archived_status.update(state='experiments_complete' if complete else 'partial_failure',phase='immutable_archive',remote_verification='see publishing commit on configured GitHub branch')
    dump(release/'status.json',archived_status)
    (release/'README.md').write_text('Full four-task comparison archive.\n'+('All convergence and evaluation gates passed.\n' if complete else 'Partial/failed run: inspect status, do not claim a complete ranking.\n')+
        'Selected weights and loss histories retained; optimizer caches and TensorBoard events remain local. Test observations, splits and source version were fixed before evaluation.\n')
    manifest={p.relative_to(release).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(release.rglob('*')) if p.is_file()}
    dump(release/'SHA256.json',manifest)
    from inventory import write_inventories
    write_inventories()
    relative=release.relative_to(REPO).as_posix()
    command(['git','add','-f',relative,'IMM-KalmanNet/experiments/comparison_suite/SHA256.json','IMM-KalmanNet/experiments/comparison_suite/FROZEN_SHA256.json'])
    command(['git','commit','-m','归档四组完整收敛对照及测试结果' if complete else '保存四组对照训练诊断与已完成结果'])
    commit=push_verified(CONFIG['github_branch'])
    return dict(release=relative,commit=commit,github=f'https://github.com/fei723/publish_papers/tree/{CONFIG["github_branch"]}/{relative}')


def training_jobs():
    return [(d,m,s) for d in CONFIG['datasets'] for m in CONFIG['neural_methods'] for s in CONFIG['seeds']]


def evaluation_jobs():
    jobs=[]
    for d in CONFIG['datasets']:
        methods=CONFIG['classical_methods']+CONFIG['neural_methods']+(['EKF','DR'] if d=='nclt' else [])
        conditions=['nominal']+(['magni_external'] if d=='magni' else [])+(['nclt_outage10','nclt_outage20','nclt_outage30','nclt_rtk'] if d=='nclt' else [])
        for condition in conditions:
            for m in methods:
                for s in (CONFIG['seeds'] if m in CONFIG['neural_methods'] else [17]):jobs.append((d,m,s,condition))
    return jobs


def full_train_args(d,m,seed,folder,resume=False):
    c=CONFIG['convergence']
    args=[sys.executable,str(SUITE/'core_matrix.py'),'train','--dataset',d,'--method',m,'--seed',str(seed),'--device','cuda','--output',str(folder),'--converge','--steps',str(c['max_updates']),
        '--batch',str(CONFIG['batch']),'--validation-frames','0','--validation-every',str(c['validation_every']),'--min-updates',str(c['min_updates']),'--patience-checks',str(c['patience_checks']),
        '--relative-tolerance',str(c['relative_tolerance']),'--min-lr-reductions',str(c['minimum_lr_reductions']),'--lr-patience-checks',str(c['lr_patience_checks']),'--min-lr',str(c['min_lr'])]
    if resume:args.append('--resume-training')
    return args


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();root=a.run_root.resolve();root.mkdir(parents=True,exist_ok=a.resume)
    lock=(root/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (root/'RUN_COMPLETE').exists():raise SystemExit('Run already complete; inspect status and poweroff flag')
    if shutil.disk_usage(root).free<5*1024**3:raise RuntimeError('Less than 5GB disk space')
    signal.signal(signal.SIGTERM,lambda signum,frame:(root/'STOP_REQUEST').touch())
    source=dict(runtime_hashes=source_hashes(),workflow_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'config.json',HERE/'supervise.py',HERE/'visualize.py']},commit=command(['git','rev-parse','HEAD']).strip(),branch=command(['git','branch','--show-current']).strip(),python=sys.executable,
        gpu=command(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader']).strip(),created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if source['branch']!=CONFIG['github_branch']:raise ValueError('Use the isolated experiment branch')
    if a.resume:
        old=json.loads((root/'source.json').read_text())
        if old.get('runtime_hashes')!=source['runtime_hashes'] or old.get('workflow_hashes')!=source['workflow_hashes']:raise ValueError('Resume runtime source differs')
        source=old
    else:
        dump(root/'source.json',source);dump(root/'config.json',CONFIG)
    state=dict(state='running',phase='preflight',pid=os.getpid(),trained=0,evaluated=0,active=None,training_jobs=[],evaluation_jobs=[],source=source)
    def update(**values):state.update(values);dump(root/'status.json',state)
    def worker(args,logpath):
        if (root/'STOP_REQUEST').exists():raise RuntimeError('Stop requested; no poweroff')
        logpath.parent.mkdir(parents=True,exist_ok=True)
        environment={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        with logpath.open('a') as log:
            proc=subprocess.Popen(args,cwd=SUITE,stdout=log,stderr=subprocess.STDOUT,env=environment)
            update(worker_pid=proc.pid,log=str(logpath))
            last=0.
            while proc.poll() is None:
                if (root/'STOP_REQUEST').exists():
                    proc.terminate()
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    raise RuntimeError('Stop requested; worker terminated; no poweroff')
                if time.time()-last>60:
                    try:training_figures(root,root/'figures/training',only=(state['active']['dataset'],state['active']['method']))
                    except Exception as e:print('plot update:',repr(e),flush=True)
                    last=time.time()
                time.sleep(10)
            return proc.returncode
    try:
        # This must succeed before the first training update.
        push_verified(CONFIG['github_branch'])
        command([sys.executable,str(EXPERIMENTS/'datasets/tools/verify_core.py')])
        command([sys.executable,str(EXPERIMENTS/'benchmark.py'),'check','--all'])
        for port in range(6006,6016):
            with socket.socket() as sock:
                try:sock.bind(('127.0.0.1',port))
                except OSError:continue
            log=(root/'tensorboard.log').open('a')
            tb=subprocess.Popen([sys.executable,'-m','tensorboard.main','--logdir',str(root/'training'),'--host','127.0.0.1','--port',str(port)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            log.close();update(tensorboard_pid=tb.pid,tensorboard_url=f'http://127.0.0.1:{port}');break
        update(phase='training')
        for d,m,seed in training_jobs():
            folder=root/'training'/d/m/f'seed{seed}'
            update(active=dict(dataset=d,method=m,seed=seed,output=str(folder)))
            success=(folder/'COMPLETE').exists()
            if success:
                stages=[folder]+list(folder.glob('expert*'))
                success=all((p/'STAGE_CONVERGED').exists() for p in stages if p.is_dir())
            if not success:
                for attempt in range(CONFIG['max_resume_retries']+1):
                    code=worker(full_train_args(d,m,seed,folder,resume=folder.exists()),root/'logs'/f'train_{d}_{m}_{seed}.log')
                    success=code==0 and (folder/'COMPLETE').exists()
                    if success:break
                    if attempt<CONFIG['max_resume_retries']:time.sleep(10)
            state['training_jobs'].append(dict(dataset=d,method=m,seed=seed,passed=success))
            update(trained=sum(j['passed'] for j in state['training_jobs']))
        if not all(j['passed'] for j in state['training_jobs']):raise RuntimeError('Some training jobs did not converge; preserving all diagnostics, no poweroff')
        update(phase='evaluation')
        jobs=evaluation_jobs();assert len(jobs)==145
        for d,m,seed,condition in jobs:
            folder=root/'evaluation'/f'{condition}__{d}__{m}__seed{seed}'
            update(active=dict(dataset=d,method=m,seed=seed,condition=condition,output=str(folder)))
            if not (folder/'COMPLETE').exists():
                args=[sys.executable,str(SUITE/'core_matrix.py'),'evaluate','--dataset',d,'--method',m,'--seed',str(seed),'--device','cpu','--split','external_test' if condition=='magni_external' else 'test','--output',str(folder)]
                if m in CONFIG['neural_methods']:args+=['--checkpoint-dir',str(root/'training'/d/m/f'seed{seed}')]
                if condition=='nclt_rtk':args+=['--sensor','rtk']
                if condition.startswith('nclt_outage'):args+=['--outage',condition.removeprefix('nclt_outage')]
                code=worker(args,root/'logs'/f'eval_{folder.name}.log')
            else:code=0
            success=code==0 and (folder/'evaluation.json').exists() and json.loads((folder/'evaluation.json').read_text())['failed']==0
            state['evaluation_jobs'].append(dict(dataset=d,method=m,seed=seed,condition=condition,passed=success))
            update(evaluated=sum(j['passed'] for j in state['evaluation_jobs']))
        training_figures(root,root/'figures/training');results(root,root/'summary')
        if not all(j['passed'] for j in state['evaluation_jobs']):raise RuntimeError('Numerical/evaluation failures retained; no poweroff')
        if (root/'STOP_REQUEST').exists():raise RuntimeError('Stop requested before upload/poweroff')
        update(phase='upload',active=None)
        publication=upload_archive(root,True)
        update(state='complete',phase='uploaded',publication=publication)
        (root/'RUN_COMPLETE').write_text(publication['commit']+'\n')
        # Only created after every success gate and a verified remote commit.
        (root/'SHUTDOWN_READY').write_text(json.dumps(publication)+'\n');os.sync()
        watcher=subprocess.run(['systemctl','is-active','immkn-experiment-poweroff.service'],capture_output=True,text=True)
        if watcher.returncode==0:
            update(phase='poweroff_watcher_ready');print('All done. Root watcher will power off.',flush=True)
        else:
            result=subprocess.run(['systemctl','--no-ask-password','poweroff'],capture_output=True,text=True)
            if result.returncode:update(phase='complete_awaiting_poweroff_permission',poweroff_error=result.stderr.strip())
    except BaseException as e:
        update(state='failed',phase='held_no_poweroff',active=None,error=repr(e),traceback=traceback.format_exc())
        try:
            training_figures(root,root/'figures/training')
            if (root/'evaluation').exists():results(root,root/'summary')
            publication=upload_archive(root,False);update(partial_publication=publication)
        except Exception as archive_error:update(archive_error=repr(archive_error))
        raise


if __name__=='__main__':main()
