"""NCLT six-method comparison worker. Fixed data, full-date validation, no test selection."""
import argparse,copy,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .data import load,clip
from .model import rollout,load_bundle
from .run import batches,distill,dump
from .single import Single
from candidates.immkn_distill_ft_v1.model import save_bundle

NAMES={'knet':'KalmanNet','split':'Split-KalmanNet','immkn':'IMM-KN v2'}


def infer(method,net,r,spec,training=False):
    if method in ('calibrated','adaptive','mismatch'):
        return rollout(r['y'],spec,controls=r['controls'],adaptive=method=='adaptive')['x']
    if method=='immkn':
        return rollout(r['y'],spec,net,True,True,controls=r['controls'],dtype=torch.float64,include_covariance_context=True)['x']
    dtype=next(net.parameters()).dtype
    y=torch.as_tensor(r['y'],dtype=dtype);u=torch.as_tensor(r['controls'],dtype=dtype)
    if y.ndim==2:y=y[None];u=u[None]
    return net(y,u)


def assess(method,net,records,spec):
    rows=[];examples=[]
    with torch.inference_mode():
        for r in records:
            try:
                out=infer(method,net,r,spec)[0].numpy();err=out[2:,:2]-r['x'][2:,:2];norm=np.linalg.norm(err,axis=-1)
                if not np.isfinite(out).all() or norm.max()>10000:raise FloatingPointError('Nonfinite or >10 km position error')
                rows.append(dict(date=r['id'],samples=len(out),rmse_position_m=float(np.sqrt(np.mean(norm**2))),peak_position_m=float(norm.max()),failure=None))
                examples.append(dict(truth=r['x'],observations=r['y'],estimate=out))
            except (RuntimeError,FloatingPointError,ValueError,np.linalg.LinAlgError) as exc:
                rows.append(dict(date=r['id'],failure=repr(exc)));examples.append(None)
    return dict(rows=rows,failed=sum(bool(r['failure']) for r in rows),mean_date_rmse_m=None if any(r['failure'] for r in rows) else float(np.mean([r['rmse_position_m'] for r in rows]))),examples


def state_dict(method,net):
    return {k:copy.deepcopy(e['net'].state_dict()) for k,e in net.entries.items()} if method=='immkn' else copy.deepcopy(net.state_dict())


def set_state(method,net,state):
    if method=='immkn':
        for k,e in net.entries.items():e['net'].load_state_dict(state[k])
    else:net.load_state_dict(state)


def run(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed+1000)
    if a.init_single is not None and a.method == 'immkn':
        raise ValueError('--init-single is only supported for KNet and Split')
    if a.init_distill is not None and a.method != 'immkn':
        raise ValueError('--init-distill is only supported for IMM-KN')
    a.output.mkdir(parents=True,exist_ok=False)
    spec,splits,source=load();valid=[clip(r,length=64 if a.smoke else None) for r in splits['validation']]
    protocol=dict(method=a.method,seed=a.seed,source=source,smoke=a.smoke,
        spec={k:np.asarray(getattr(spec,k)).tolist() for k in ('a','h','q','r','transition')},
        initialization='same two-frame measured-position/motion warm start for all methods; no reference state',
        missing='predict only, freeze measurement GRU; real raw missingness preserved',
        observation_noise='real sensors; no artificial noise augmentation',
        validation='complete two held-out validation dates, equal mean of per-date position RMSE; includes step0',
        training='position MSE / trace(R), uniform train date then uniformly sampled valid clip start, same minibatch RNG per seed',
        distill_updates_per_head=a.distill_steps,teacher_frames=a.teacher_frames,teacher_clips_per_date=3,
        covariance_math='FP64 filter, FP32 networks, stable spectral floor backward' if a.method=='immkn' else None,
        frames=a.frames,burn_in=a.burn_in,batch=a.batch,updates_cap=a.updates,min_updates=a.min_updates,patience=a.patience,
        eval_every=a.eval_every,improvement_relative=a.improvement,device='cpu',threads=1,
        stop_rule='stop after patience validations without relative improvement after min_updates; cap is not proof of convergence',
        budget_note='v2 distillation counted separately per head; not equal FLOPs/updates across architectures',
        learning_rate=3e-5 if a.method=='immkn' else 1e-4,
        split_optimizer='author alternating P/S parameter groups each update; common position MSE replaces author all-state Huber' if a.method=='split' else None,
        numerical_failure='nonfinite gradient/loss fails training; nonfinite estimate or >10km position error marks failed date',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    dump(a.output/'protocol.json',protocol)
    if a.method=='immkn':
        dump(a.output/'status.json',dict(phase='distilling',seed=a.seed,updates_per_head=a.distill_steps))
        args=SimpleNamespace(**vars(a),distill_eval_every=100)
        if a.init_distill is None:
            net=distill(batches(splits['train'],a.teacher_frames,3),batches(splits['validation'],a.teacher_frames,3),spec,args)
            distill_path = a.output/'distill.pt'
        else:
            distill_path = a.init_distill.resolve()
            net = load_bundle(distill_path)
            if (net.metadata.get('dataset'), net.metadata.get('seed')) != ('nclt', a.seed) or not net.protocol.get('controlled_nclt'):
                raise ValueError('Distillation checkpoint must match the NCLT task and seed')
        protocol['distill_checkpoint'] = str(distill_path)
        protocol['distill_checkpoint_sha256'] = hashlib.sha256(distill_path.read_bytes()).hexdigest()
        params=[p for e in net.entries.values() for p in e['net'].parameters()]
        groups=[params];opts=[torch.optim.Adam(params,lr=3e-5)]
    else:
        net=Single(spec,a.method)
        if a.init_single is not None:
            path = a.init_single.resolve()
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if (checkpoint['method'], checkpoint['seed']) != (a.method, a.seed):
                raise ValueError('Teacher checkpoint method or seed mismatch')
            if checkpoint['data_sha256'] != source['sha256']:
                raise ValueError('Teacher checkpoint dataset mismatch')
            net.load_state_dict(checkpoint['state'])
            protocol['teacher_pretraining'] = dict(
                checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                target='analytical IMM fused position',
                updates=checkpoint['updates'],
            )
        params=list(net.parameters());groups=net.parameter_groups()
        opts=[torch.optim.Adam(g,lr=1e-4) for g in groups]
    protocol['parameters']=sum(p.numel() for p in params);dump(a.output/'protocol.json',protocol)
    started=time.time();best=float('inf');best_state=None;best_step=None;stale=0;reference=float('inf');history=[]
    reason='update_cap';step=0
    best_finetuned = None
    def checkpoint(step,loss=None,gradient=None):
        nonlocal best,best_state,best_step,stale,reference,best_finetuned
        report,_=assess(a.method,net,valid,spec);v=report['mean_date_rmse_m']
        significant=v is not None and (not np.isfinite(reference) or v<reference*(1-a.improvement))
        stale=0 if significant else stale+1
        if significant:reference=v
        if v is not None and v<best:
            best=v;best_step=step;best_state=state_dict(a.method,net)
            metadata=dict(method=a.method,seed=a.seed,selected_step=step,validation_rmse_m=v,protocol=protocol)
            if a.method=='immkn':save_bundle(a.output/'weights.pt',net,metadata)
            else:torch.save(dict(state=best_state,metadata=metadata),a.output/'weights.pt')
        if a.method == 'immkn' and step > 0 and v is not None and (best_finetuned is None or v < best_finetuned[0]):
            best_finetuned = (v, step)
            save_bundle(a.output/'best_finetuned.pt', net, dict(method=a.method, seed=a.seed,
                        selected_step=step, validation_rmse_m=v, protocol=protocol))
        row=dict(step=step,loss=loss,gradient_norm=gradient,validation_rmse_m=v,validation_rows=report['rows'],best_step=best_step,stale_validations=stale,seconds=time.time()-started)
        history.append(row);dump(a.output/'training.json',history)
        dump(a.output/'status.json',dict(phase='training',step=step,cap=a.updates,best_step=best_step,best_validation_rmse_m=best if np.isfinite(best) else None,stale_validations=stale))
        print(a.method,a.seed,json.dumps({k:row[k] for k in ('step','loss','validation_rmse_m','best_step','stale_validations')}),flush=True)
    checkpoint(0)
    train=splits['train'];starts=[np.flatnonzero(np.isfinite(r['y']).all(-1)&(np.arange(len(r['y']))<=len(r['y'])-a.frames)) for r in train]
    for step in range(1,a.updates+1):
        clips=[]
        for i in rng.integers(0,len(train),a.batch):clips.append(clip(train[i],int(rng.choice(starts[i])),a.frames))
        r={k:np.stack([c[k] for c in clips]) for k in ('x','y','controls')}
        # Only Split alternates author factor groups; the gain is not modified.
        active_group=(step-1)%len(groups)
        for j,g in enumerate(groups):
            for param in g:param.requires_grad_(j==active_group)
        est=infer(a.method,net,r,spec,training=True)
        target=torch.tensor(r['x'][:,:,0:2],dtype=est.dtype)
        loss=(est[:,a.burn_in:,:2]-target[:,a.burn_in:]).square().sum(-1).mean()/float(np.trace(spec.r))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        for opt in opts:opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.method == 'immkn':
            grads = [p.grad for p in groups[active_group] if p.grad is not None]
            squared_norm = sum(g.detach().double().square().sum() for g in grads)
            grad = squared_norm.sqrt()
            if not torch.isfinite(grad):
                raise FloatingPointError(f'Nonfinite gradient at update {step}')
            with torch.no_grad():
                factor = min(1.0, 1.0 / (float(grad) + 1e-12))
                for g in grads:
                    g.mul_(factor)
        else:
            grad = torch.nn.utils.clip_grad_norm_(groups[active_group], 1., error_if_nonfinite=True)
        opts[active_group].step()
        if step%10==0:
            dump(a.output/'status.json',dict(phase='training',step=step,cap=a.updates,best_step=best_step,best_validation_rmse_m=best if np.isfinite(best) else None,train_loss=float(loss.detach())))
        if step%a.eval_every==0 or step==a.updates:
            checkpoint(step,float(loss.detach()),float(grad))
            if step>=a.min_updates and stale>=a.patience:reason='validation_plateau';break
    if best_state is None:raise FloatingPointError('No valid validation checkpoint')
    set_state(a.method,net,best_state)
    summary=dict(method=a.method,seed=a.seed,executed_updates=step,selected_step=best_step,best_validation_rmse_m=best,stop_reason=reason,converged_by_configured_rule=reason=='validation_plateau',training_seconds=time.time()-started)
    if a.method == 'immkn':
        summary.update(best_finetuned_step=None if best_finetuned is None else best_finetuned[1],
                       best_finetuned_validation_rmse_m=None if best_finetuned is None else best_finetuned[0])
        variants = {'distill_only': load_bundle(distill_path)}
        if best_finetuned is not None:
            variants['distill_finetuned'] = load_bundle(a.output/'best_finetuned.pt')
    dump(a.output/'training_summary.json',summary);dump(a.output/'status.json',dict(phase='evaluating',**summary))
    for condition,sensor,outage in [('gps','gps',0),('gps_outage10','gps',10),('gps_outage20','gps',20),('gps_outage30','gps',30),('rtk_sensitivity','rtk',0)]:
        records=splits['test'] if sensor=='gps' else load('rtk')[1]['test']
        records=[clip(r,length=64 if a.smoke else None,outage=outage) for r in records]
        report,examples=assess(a.method,net,records,spec);dump(a.output/condition/'evaluation.json',report)
        for i,ex in enumerate(examples):
            if ex is not None:np.savez_compressed(a.output/condition/f'example_{i}.npz',**ex)
        if a.method == 'immkn':
            for variant, variant_model in variants.items():
                variant_report, _ = assess(a.method, variant_model, records, spec)
                dump(a.output/variant/condition/'evaluation.json', variant_report)
        print(a.method,a.seed,condition,report['mean_date_rmse_m'],'failed',report['failed'],flush=True)
    dump(a.output/'status.json',dict(phase='complete',**summary));(a.output/'COMPLETE').write_text('Training and five held-out conditions completed; inspect failure counts.\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--method',choices=list(NAMES),required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init-distill',type=Path);p.add_argument('--init-single',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--distill-steps',type=int,default=1200);p.add_argument('--teacher-frames',type=int,default=256);p.add_argument('--updates',type=int,default=3000);p.add_argument('--min-updates',type=int,default=600);p.add_argument('--patience',type=int,default=6);p.add_argument('--eval-every',type=int,default=100);p.add_argument('--improvement',type=float,default=.001);p.add_argument('--frames',type=int,default=64);p.add_argument('--burn-in',type=int,default=8);p.add_argument('--batch',type=int,default=8);a=p.parse_args()
    try:run(a)
    except Exception as exc:
        if a.output.exists():dump(a.output/'FAILURE.json',dict(method=a.method,seed=a.seed,error=repr(exc)))
        raise

if __name__=='__main__':main()
