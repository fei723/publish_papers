"""Four core experiments: audit, train, validate, explicitly evaluate, smoke check."""
import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from suite_paths import ROOT
from .data import CONFIG, load_task, audit, observation_for
from .models import build, normalize


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def protocol(task,method,seed):
    return dict(config=CONFIG,dataset=task.name,method=method,seed=seed,source=task.metadata,
        spec={k:np.asarray(getattr(task.spec,k)).tolist() for k in ('a','h','q','r','transition','position')},
        initialized_from='noisy first2 positions; unobserved velocity zero' if not task.controlled else 'first valid GPS plus measured wheel/IMU motion',
        gaps='observations masked; no measurement update; hold neural measurement memory',
        test_evaluated=False,architecture_version='task_adaptation_v1',
        task_signature=signature(task),source_hashes=source_hashes())


def source_hashes():
    files=list(Path(__file__).resolve().parent.glob('*.py'))+[ROOT/'candidates/structured_imm/model.py',ROOT/'configs/core_matrix.json',ROOT/'converged_training.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def signature(task):
    blob=json.dumps({k:np.asarray(getattr(task.spec,k)).tolist() for k in ('a','h','q','r','transition','position')},sort_keys=True)
    return hashlib.sha256((task.name+str(task.metadata.get('calibration_sensor',''))+blob).encode()).hexdigest()


def tensors(task,record,split,index,device,dtype=torch.float32,frames=None,outage=0,trial=0):
    count=len(record['x']) if frames is None else min(frames,len(record['x']))
    short=dict(record)
    for key in ('x','y','controls'):
        if key in short:short[key]=short[key][:count]
    o=observation_for(task,short,split,index,outage,trial=trial)
    valid=torch.tensor(o['valid'][:count],device=device)[None]
    y=torch.tensor(np.where(o['valid'][:,None],o['y'],0)[:count],device=device,dtype=dtype)[None]
    x=torch.tensor(record['x'][:count],device=device,dtype=dtype)[None]
    yn,xn,offset=normalize(task,y,x)
    u=None if o['controls'] is None else torch.tensor(o['controls'][:count],device=device,dtype=dtype)[None]
    return dict(y=yn,x=xn,offset=offset,valid=valid,controls=u,observation=o,rawx=x)


def prediction(net,b):
    return net(b['y'],b['valid'],b['controls'])


def balanced(rows,key='rmse_position_m'):
    if not rows or any(r.get('failure') for r in rows):
        return None
    groups=defaultdict(list)
    for r in rows:
        groups[r['group']].append(r[key])
    return float(np.mean([np.mean(v) for v in groups.values()]))


def metrics(task,record,b,est,aux):
    raw=est.detach().cpu().numpy()[0]*task.unit+b['offset'].cpu().numpy()[0]
    truth=record['x'][:len(raw)]
    if not np.isfinite(raw).all():
        return dict(failure='nonfinite estimate')
    pos=list(task.spec.position)
    e=np.linalg.norm(raw[:,pos]-truth[:,pos],axis=-1)
    velocity=[2,3] if task.controlled else [1,3]
    ve=np.linalg.norm(raw[:,velocity]-truth[:,velocity],axis=-1)
    result=dict(rmse_x_m=float(np.sqrt(np.mean((raw[2:,pos[0]]-truth[2:,pos[0]])**2))),rmse_y_m=float(np.sqrt(np.mean((raw[2:,pos[1]]-truth[2:,pos[1]])**2))),failure=None,rmse_position_m=float(np.sqrt(np.mean(e[2:]**2))),rmse_velocity_m_s=float(np.sqrt(np.mean(ve[2:]**2))),peak_position_m=float(e[2:].max()))
    if task.name=='cvct' and 'probability' in aux:
        result['mode_accuracy']=float((aux['probability'][0,2:].argmax(-1).cpu().numpy()==record['mode'][2:len(raw)]).mean())
    o=b['observation']
    if o['outage_end']>o['outage_start']:
        start,end=o['outage_start'],o['outage_end']
        recovery=np.flatnonzero(o['valid'][end:])+end
        threshold=max(1.,1.1*float(e[start-1]));recovery_s=None
        if len(recovery):
            first=int(recovery[0])
            for t in range(first,min(len(e)-2,first+60)):
                if (e[t:t+3]<=threshold).all():
                    recovery_s=t-first;break
        result['outage']=dict(start=start,end=end,removed_measurements=o['removed_measurements'],error_before_outage_m=float(e[start-1]),error_at_end_m=float(e[min(end-1,len(e)-1)]),peak_error_m=float(e[start:end].max()),first_valid_after_end=None if not len(recovery) else int(recovery[0]),recovery_s=recovery_s,recovery_threshold_m=threshold,recovery_horizon_s=60,recovery_required_consecutive_samples=3)
    return result


def assess(task,net,split='validation',device='cpu',smoke=False,outage=0,validation_frames=600):
    dtype=next(net.parameters(),next(net.buffers())).dtype
    net.eval();rows=[];example=None
    records=task.splits[split][:2] if smoke else task.splits[split]
    with torch.inference_mode():
        repeats=CONFIG['evaluation_noise_repeats'][task.name] if split in ('test','external_test') and not smoke else 1
        for i,trial,r in [(i,trial,r) for i,r in enumerate(records) for trial in range(repeats)]:
            frames=64 if smoke else (validation_frames or None) if split=='validation' else None
            b=tensors(task,r,split,i,device,dtype,frames=frames,outage=outage,trial=trial)
            start=time.perf_counter()
            try:
                est,aux=prediction(net,b);row=metrics(task,r,b,est,aux)
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as e:
                row=dict(failure=repr(e));est=aux=None
            row.update(trajectory=str(r['id']),trial=trial,group=r['group'],seconds=time.perf_counter()-start,samples=b['y'].shape[1])
            if task.name=='magni':
                row.update(motion=r['motion'],robot_role=r['reference']['role'],cohort=r['reference']['cohort'])
            rows.append(row)
            if example is None and est is not None:
                example=dict(truth=r['x'][:est.shape[1]],observations=b['observation']['y'][:est.shape[1]],valid=b['valid'].cpu().numpy()[0],estimate=(est*task.unit+b['offset']).cpu().numpy()[0],position=np.array(task.spec.position))
                if 'probability' in aux:
                    example['probability']=aux['probability'].cpu().numpy()[0]
    return dict(scope='smoke, not performance' if smoke else split,rows=rows,failed=sum(bool(r['failure']) for r in rows),group_balanced_position_rmse_m=balanced(rows),group_balanced_velocity_rmse_m_s=balanced(rows,'rmse_velocity_m_s')),example


def choose_single(task,smoke=False,validation_frames=600):
    """Nominal model selected using validation only, shared by KNet and Split."""
    best=None;grid=[]
    # Local exact linear controlled Kalman filter, same data, no reference state init.
    for j,A in enumerate(task.spec.a):
        values=[]
        for i,r in enumerate(task.splits['validation'][:2] if smoke else task.splits['validation']):
            o=observation_for(task,r,'validation',i);H=task.spec.h;Q=task.spec.q;R=task.spec.r
            count=min(64 if smoke else (validation_frames or len(r['x'])),len(r['x']))
            x=o['y'][0]@np.linalg.pinv(H).T;P=np.eye(len(x));est=[x.copy()]
            begin=1 if task.controlled else 2
            if not task.controlled:
                x=o['y'][1]@np.linalg.pinv(H).T;est.append(x.copy())
            else:
                u=o['controls'][0];v=(u[0]+u[1])/2;x[2:]=[v*np.cos(u[2]),v*np.sin(u[2]),u[2],u[3]];est[0]=x.copy()
            for t in range(begin,count):
                x=A@x;P=A@P@A.T+Q
                if task.controlled:
                    u=o['controls'][t];v=(u[0]+u[1])/2*CONFIG['nclt']['hypotheses'][j]
                    vx,vy=v*np.cos(u[2]),v*np.sin(u[2]);x+=np.array([vx,vy,vx,vy,u[2],u[3]])
                if o['valid'][t]:
                    K=np.linalg.solve(H@P@H.T+R,H@P).T;x+=K@(o['y'][t]-H@x)
                    B=np.eye(len(x))-K@H;P=B@P@B.T+K@R@K.T
                est.append(x.copy())
            pos=list(task.spec.position);e=np.array(est)[2:,pos]-r['x'][2:count,pos]
            values.append(dict(group=r['group'],rmse_position_m=float(np.sqrt(np.mean(np.sum(e**2,-1)))),failure=None))
        score=balanced(values);grid.append(dict(index=j,score_m=score))
        if best is None or score<best[0]:
            best=(score,j)
    return dict(index=best[1],grid=grid,source='validation analytic KF, no test labels; smoke selection is temporary' if smoke else 'validation analytic KF; no test labels')


def training_records(task,device,smoke=False):
    rows=task.splits['train'][:2] if smoke else task.splits['train']
    return [tensors(task,r,'train',i,device,frames=80 if smoke else None) for i,r in enumerate(rows)]


def minibatch(data,rng,length,batch,task):
    parts=[];modes=[]
    for i in rng.integers(0,len(data),batch):
        d=data[i];maxstart=d['y'].shape[1]-length
        candidates=np.flatnonzero(d['valid'][0,:maxstart+1].cpu().numpy()) if task.controlled else np.arange(maxstart+1)
        if not len(candidates):
            raise ValueError('No valid training initialization')
        start=int(rng.choice(candidates));end=start+length
        row={k:(None if d[k] is None else d[k][:,start:end]) for k in ('y','x','valid','controls')}
        # Recenter sampled windows at their own first noisy observation.
        offset=torch.zeros_like(row['x'][:,:1]);offset[:,:,list(task.spec.position)]=row['y'][:,:1]
        H=row['y'].new_tensor(task.spec.h)
        row['y']=row['y']-offset@H.T;row['x']=row['x']-offset
        parts.append(row)
        if task.name=='cvct':
            labels=task.splits['train'][i]['mode'][start:end]
            modes.append(torch.tensor(labels,device=row['y'].device)[None])
    result={k:None if parts[0][k] is None else torch.cat([r[k] for r in parts]) for k in parts[0]}
    if modes:
        result['mode']=torch.cat(modes)
    return result


def train(task,a,out):
    out.mkdir(parents=True,exist_ok=a.resume_training)
    p=protocol(task,a.method,a.seed);p.update(smoke=a.smoke,updates_per_stage=a.steps,batch=a.batch,sequence=32 if a.smoke else CONFIG['training']['sequence'],convergence_profile=a.converge,validation_frames=a.validation_frames)
    if a.resume_training and (out/'protocol.json').exists():
        old=json.loads((out/'protocol.json').read_text())
        for key in ('dataset','method','seed','task_signature','source_hashes','smoke','updates_per_stage','batch','convergence_profile','validation_frames'):
            if old.get(key)!=p.get(key):raise ValueError('Resume mismatch: '+key)
    dump(out/'protocol.json',p)
    try:
        torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
        selection=choose_single(task,a.smoke,a.validation_frames) if a.method in ('knet','split') else dict(index=0)
        dump(out/'single_model_selection.json',selection)
        net=build(task,a.method,index=selection['index'],seed=a.seed).float().to(a.device)
        data=training_records(task,a.device,a.smoke)
        # Reference scales computed from training only, including no test statistics.
        scale=torch.cat([b['x'][0] for b in data]).std(0).clamp_min(1.)
        # Position remains normalized by nominal observation noise, not by
        # whole-route spread, which would hide tracking error on long routes.
        scale[list(task.spec.position)]=1.
        p['loss_state_scales_normalized']=scale.cpu().tolist();dump(out/'protocol.json',p)

        def state_loss(est,b):
            error=est[:,8:]-b['x'][:,8:]
            if task.controlled:
                angular=(error[:,:,4]*task.unit+np.pi)%(2*np.pi)-np.pi
                error=torch.cat([error[:,:,:4],angular[:,:,None]/task.unit,error[:,:,5:]],-1)
            return (error/scale).square().mean()

        def fit(model,folder,fusion=False):
            folder.mkdir(parents=True,exist_ok=True)
            if a.method=='split':
                opts=[torch.optim.Adam(g,lr=1e-4) for g in model.net.groups()]
            else:
                opts=[torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=3e-4 if a.method=='immkn' else 5e-4 if fusion else 1e-4,weight_decay=.01)]
            if a.converge:
                from converged_training import fit_stage
                policy=dict(max_updates=a.steps,min_updates=a.min_updates,patience_checks=a.patience_checks,
                    relative_tolerance=a.relative_tolerance,minimum_lr_reductions=a.min_lr_reductions,
                    lr_patience_checks=a.lr_patience_checks,min_lr=a.min_lr,validation_every=a.validation_every)
                def make_loss():
                    b=minibatch(data,rng,CONFIG['training']['sequence'],a.batch,task)
                    est,aux=prediction(model,b);loss=state_loss(est,b)
                    if fusion and 'mode' in b:
                        prob=aux['probability'][:,8:].clamp_min(1e-12)
                        loss=loss+.1*torch.nn.functional.nll_loss(prob.log().flatten(0,1),b['mode'][:,8:].flatten())/np.log(len(task.spec.a))
                    if a.method=='immkn' and aux.get('diagnostics'):
                        nll=torch.stack([d['predictive_nll'] for d in aux['diagnostics']],1)
                        mask=b['valid'][:,2:] if not task.controlled else b['valid'][:,1:]
                        if mask.any():loss=loss+.01*nll[mask].mean()
                        loss=loss+.001*torch.stack([d['modulation'].square().mean() for d in aux['diagnostics']]).mean()
                    return loss
                def validate():
                    return assess(task,model,device=a.device,validation_frames=a.validation_frames)[0]
                def checkpoint(model,step,value):
                    return dict(architecture='core_matrix_v1',method=a.method,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},index=selection['index'],seed=a.seed,selected_step=step,validation_rmse_m=value,task_signature=signature(task))
                fit_stage(model,opts,make_loss,validate,checkpoint,folder,rng,a.device,policy,resume=a.resume_training)
                return
            history=[];best=float('inf')
            for step in range(a.steps+1):
                if step%CONFIG['training']['validation_every']==0 or step==a.steps:
                    report,_=assess(task,model,device=a.device,smoke=a.smoke)
                    value=report['group_balanced_position_rmse_m']
                    history.append(dict(step=step,loss=None if step==0 else float(loss.detach()),validation_rmse_m=value,failed=report['failed']))
                    dump(folder/'training.json',dict(history=history,finished=step==a.steps))
                    print(task.name,a.method,folder.name,history[-1],flush=True)
                    if value is not None and value<best:
                        best=value;torch.save(dict(architecture='core_matrix_v1',method=a.method,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},index=selection['index'],seed=a.seed,selected_step=step,task_signature=signature(task)),folder/'weights.pt')
                if step==a.steps:
                    break
                model.train()
                b=minibatch(data,rng,32 if a.smoke else CONFIG['training']['sequence'],a.batch,task)
                est,aux=prediction(model,b);loss=state_loss(est,b)
                if fusion and 'mode' in b:
                    prob=aux['probability'][:,8:].clamp_min(1e-12)
                    loss=loss+.1*torch.nn.functional.nll_loss(prob.log().flatten(0,1),b['mode'][:,8:].flatten())/np.log(len(task.spec.a))
                if a.method=='immkn' and aux.get('diagnostics'):
                    nll=torch.stack([d['predictive_nll'] for d in aux['diagnostics']],1)
                    mask=b['valid'][:,2:] if not task.controlled else b['valid'][:,1:]
                    if mask.any():
                        loss=loss+.01*nll[mask].mean()
                    mod=torch.stack([d['modulation'].square().mean() for d in aux['diagnostics']]).mean();loss=loss+.001*mod
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                opt=opts[step%len(opts)];model.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10)
                if not torch.isfinite(norm):
                    raise FloatingPointError('nonfinite training gradient')
                opt.step()
            if not (folder/'weights.pt').exists():
                raise FloatingPointError('No finite validation checkpoint')
            model.load_state_dict(torch.load(folder/'weights.pt',map_location=a.device,weights_only=False)['state'])
            model.eval()

        if a.method=='ensknets':
            for i,expert in enumerate(net.experts):
                fit(expert,out/f'expert{i}')
                expert.requires_grad_(False)
            fit(net,out,fusion=True)
        else:
            fit(net,out)
        report,example=assess(task,net,device=a.device,smoke=a.smoke,validation_frames=a.validation_frames)
        dump(out/'validation.json',report)
        if example is not None:
            np.savez_compressed(out/'validation_example.npz',**example)
        if (out/'FAILURE.json').exists():(out/'FAILURE.json').unlink()
        (out/'COMPLETE').write_text('Smoke only\n' if a.smoke else 'Training complete, selected on validation; no test accessed.\n')
    except Exception as e:
        dump(out/'FAILURE.json',dict(error=repr(e)));raise


def evaluate(task,a,out):
    source=a.checkpoint_dir
    if a.method.startswith('IMM_') or a.method in ('DR','EKF'):
        net=build(task,'IMM_calibrated' if a.method=='DR' else a.method,seed=17).double().to(a.device)
    else:
        if source is None:
            raise ValueError('--checkpoint-dir required for a trained method')
        p=json.loads((source/'protocol.json').read_text())
        if p['smoke'] and not a.smoke:
            raise ValueError('Smoke checkpoint cannot enter formal evaluation')
        ck=torch.load(source/'weights.pt',map_location=a.device,weights_only=False)
        if ck['task_signature']!=signature(task) or ck['method']!=a.method:
            raise ValueError('Checkpoint task/method/prior mismatch')
        net=build(task,a.method,index=ck['index'],seed=a.seed).float().to(a.device)
        net.load_state_dict(ck['state'])
    split=a.split
    if split not in task.splits:
        raise ValueError('Unavailable split '+split)
    out.mkdir(parents=True,exist_ok=False)
    p=protocol(task,a.method,a.seed);p.update(test_evaluated=split in ('test','external_test'),smoke=a.smoke,outage_seconds=a.outage,checkpoint_dir=None if source is None else str(source))
    dump(out/'protocol.json',p)
    if a.method=='DR':
        if not task.controlled:
            raise ValueError('DR only available for NCLT')
        original=net.forward
        def dead_reckoning(y,valid,controls):
            mask=torch.zeros_like(valid);mask[:,0]=True
            return original(y,mask,controls)
        net.forward=dead_reckoning
    report,example=assess(task,net,split=split,device=a.device,smoke=a.smoke,outage=a.outage,validation_frames=a.validation_frames)
    dump(out/'evaluation.json',report)
    if example is not None:
        np.savez_compressed(out/'example.npz',**example)
    (out/'COMPLETE').write_text('All requested trajectories attempted; inspect failures.\n')
    print(task.name,a.method,report['group_balanced_position_rmse_m'],report['failed'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','plan','train','evaluate'])
    p.add_argument('--dataset',choices=CONFIG['datasets'])
    p.add_argument('--method',choices=CONFIG['methods']+['DR','EKF'])
    p.add_argument('--sensor',choices=['gps','rtk'],default='gps')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=CONFIG['training']['updates'])
    p.add_argument('--batch',type=int,default=CONFIG['training']['batch'])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--split',choices=['validation','test','external_test'],default='validation')
    p.add_argument('--outage',type=int,choices=CONFIG['nclt']['outage_seconds'],default=0)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--checkpoint-dir',type=Path)
    p.add_argument('--converge',action='store_true')
    p.add_argument('--resume-training',action='store_true')
    p.add_argument('--validation-frames',type=int,default=600,help='0 means full validation sequences')
    p.add_argument('--validation-every',type=int,default=250)
    p.add_argument('--min-updates',type=int,default=2000)
    p.add_argument('--patience-checks',type=int,default=8)
    p.add_argument('--relative-tolerance',type=float,default=.001)
    p.add_argument('--min-lr-reductions',type=int,default=2)
    p.add_argument('--lr-patience-checks',type=int,default=2)
    p.add_argument('--min-lr',type=float,default=1e-6)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if a.converge and (a.smoke or a.steps<a.min_updates):p.error('Convergence mode needs formal data and max steps >= min updates')
    if a.validation_frames<0 or a.validation_every<1 or a.patience_checks<1:p.error('Invalid validation/stopping configuration')
    if a.steps<1 or a.batch<1:
        p.error('steps/batch must be positive')
    if a.action=='plan':
        jobs=[dict(dataset=d,method=m,seed=s) for d in CONFIG['datasets'] for m in CONFIG['methods'] for s in (CONFIG['seeds'] if not m.startswith('IMM_') else [17])]
        jobs += [dict(dataset='nclt',method=m,seed=17) for m in ('EKF','DR')]
        dump(a.output,dict(config=CONFIG,training_jobs=[j for j in jobs if not j['method'].startswith('IMM_') and j['method'] not in ('EKF','DR')],classical_jobs=[j for j in jobs if j['method'].startswith('IMM_') or j['method'] in ('EKF','DR')],test_runs_automatically=False));return
    if a.action=='audit':
        names=[a.dataset] if a.dataset else CONFIG['datasets']
        dump(a.output,{name:audit(load_task(name,a.sensor)) for name in names});print(a.output);return
    if a.dataset is None or a.method is None:
        p.error('--dataset and --method required')
    if a.outage and (a.dataset!='nclt' or a.action!='evaluate'):
        p.error('--outage is for NCLT explicit evaluation only')
    if a.action=='train' and a.method not in ('knet','split','ensknets','immkn'):
        p.error('Classical methods do not train; use evaluate')
    task=load_task(a.dataset,a.sensor)
    if a.action=='train':
        train(task,a,a.output)
    else:
        evaluate(task,a,a.output)


if __name__=='__main__':
    main()
