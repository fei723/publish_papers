"""Validation-only stopping, LR reduction and exact training-state resume."""
import json
import math
from pathlib import Path
import time
import torch


class Plateau:
    def __init__(self,tolerance,patience,min_updates,min_reductions):
        self.tolerance=tolerance;self.patience=patience;self.min_updates=min_updates;self.min_reductions=min_reductions
        self.anchor=None;self.stale=0
    def observe(self,value,step,reductions):
        if value is None or not math.isfinite(value):
            self.stale+=1;return False
        if self.anchor is None or value<self.anchor*(1-self.tolerance):
            self.anchor=value;self.stale=0
        else:self.stale+=1
        return step>=self.min_updates and self.stale>=self.patience and reductions>=self.min_reductions


def atomic_save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(value,temporary);temporary.replace(path)


def fit_stage(model,opts,loss_fn,validate,checkpoint,folder,rng,device,policy,resume=False):
    from tasks.core_matrix.runner import dump
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    latest=folder/'last_training.pt';statefile=folder/'convergence.json'
    if (folder/'STAGE_CONVERGED').exists():
        state=json.loads(statefile.read_text())
        if state['policy']!=policy:raise ValueError('Convergence policy changed')
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=device,weights_only=False)['state'])
        old=torch.load(latest,map_location='cpu',weights_only=False)
        rng.bit_generator.state=old['numpy_rng'];torch.set_rng_state(old['torch_rng_cpu'])
        if torch.cuda.is_available():torch.cuda.set_rng_state_all([v.cpu() for v in old['torch_rng_cuda']])
        model.eval();return state
    tracker=Plateau(policy['relative_tolerance'],policy['patience_checks'],policy['min_updates'],policy['minimum_lr_reductions'])
    schedulers=[torch.optim.lr_scheduler.ReduceLROnPlateau(o,mode='min',factor=.5,patience=policy['lr_patience_checks'],threshold=policy['relative_tolerance'],threshold_mode='rel',min_lr=policy['min_lr']) for o in opts]
    initial_lr=[g['lr'] for o in opts for g in o.param_groups]
    history=[];start=0;best=math.inf;started=time.time();loss_values=[];last_loss=None
    if latest.exists():
        if not resume:raise FileExistsError('Training state exists; explicit resume required')
        old=torch.load(latest,map_location=device,weights_only=False)
        if old['policy']!=policy:raise ValueError('Resume policy differs')
        model.load_state_dict(old['model'])
        for o,v in zip(opts,old['optimizers']):o.load_state_dict(v)
        for scheduler,v in zip(schedulers,old['schedulers']):scheduler.load_state_dict(v)
        tracker.__dict__.update(old['plateau']);rng.bit_generator.state=old['numpy_rng'];torch.set_rng_state(old['torch_rng_cpu'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state_all([v.cpu() for v in old['torch_rng_cuda']])
        history=old['history'];start=old['step'];best=old['best'];initial_lr=old['initial_lr'];last_loss=old['last_loss']
        log=folder/'loss.jsonl'
        if log.exists():
            kept=[]
            lines=log.read_text().splitlines()
            for i,line in enumerate(lines):
                try:entry=json.loads(line)
                except json.JSONDecodeError:
                    if i==len(lines)-1:continue
                    raise
                if entry['step']<=start:kept.append(line)
            log.write_text('\n'.join(kept)+('\n' if kept else ''))
    if resume and statefile.exists():
        done=json.loads(statefile.read_text())
        if done.get('converged') and done['step']==start:
            model.load_state_dict(torch.load(folder/'weights.pt',map_location=device,weights_only=False)['state']);model.eval()
            (folder/'STAGE_CONVERGED').write_text('Recovered completed convergence checkpoint.\n')
            return done
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(folder/'tensorboard'))
    except ImportError:writer=None
    converged=False
    try:
        for step in range(start,policy['max_updates']+1):
            check=(step%policy['validation_every']==0 or step==policy['max_updates'])
            if check and (not history or history[-1]['step']!=step):
                model.eval();report=validate();value=report['group_balanced_position_rmse_m']
                if value is not None and value<best:
                    best=value;atomic_save(folder/'weights.pt',checkpoint(model,step,value))
                before=[g['lr'] for o in opts for g in o.param_groups]
                if value is not None:
                    for scheduler in schedulers:scheduler.step(value)
                after=[g['lr'] for o in opts for g in o.param_groups]
                reductions=min(int(round(math.log2(initial/max(current,1e-30)))) for initial,current in zip(initial_lr,after))
                converged=tracker.observe(value,step,reductions)
                row=dict(step=step,loss_mean=None if not loss_values else sum(loss_values)/len(loss_values),loss=last_loss,
                    validation_rmse_m=value,failed=report['failed'],learning_rates=after,lr_reductions=reductions,plateau_checks=tracker.stale,seconds=time.time()-started)
                history.append(row);loss_values=[]
                dump(folder/'training.json',dict(history=history,finished=converged,profile='convergence_v1'))
                dump(statefile,dict(policy=policy,converged=converged,step=step,best_validation_rmse_m=None if not math.isfinite(best) else best,plateau=tracker.__dict__,lr_reductions=reductions))
                print(folder.name,row,flush=True)
                if writer:
                    if value is not None:writer.add_scalar('validation/position_rmse_m',value,step)
                    for i,lr in enumerate(after):writer.add_scalar(f'learning_rate/{i}',lr,step)
                    writer.flush()
                atomic_save(latest,dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},optimizers=[o.state_dict() for o in opts],schedulers=[s.state_dict() for s in schedulers],
                    numpy_rng=rng.bit_generator.state,torch_rng_cpu=torch.get_rng_state(),torch_rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    step=step,best=best,initial_lr=initial_lr,history=history,plateau=tracker.__dict__,last_loss=last_loss,policy=policy))
                if converged:break
            if step==policy['max_updates']:break
            model.train();loss=loss_fn()
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at update{step+1}')
            opt=opts[step%len(opts)];model.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            if not torch.isfinite(norm):raise FloatingPointError(f'nonfinite gradient at update{step+1}')
            opt.step();last_loss=float(loss.detach());loss_values.append(last_loss)
            if (step+1)%10==0:
                row=dict(step=step+1,loss=last_loss,gradient_norm=float(norm),seconds=time.time()-started)
                with (folder/'loss.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if writer:writer.add_scalar('train/loss',last_loss,step+1)
        if not converged:
            raise RuntimeError('Maximum updates reached without declared validation convergence; not marked complete')
        model.load_state_dict(torch.load(folder/'weights.pt',map_location=device,weights_only=False)['state']);model.eval()
        (folder/'STAGE_CONVERGED').write_text('Validation plateau and LR reduction criteria passed.\n')
        return json.loads(statefile.read_text())
    finally:
        if writer:writer.close()
