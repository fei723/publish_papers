"""Train new linear IMM candidate on the unchanged CV/CT training/validation cache."""
import argparse,hashlib,time,torch,numpy as np
from common import CONFIG,RUN,CACHE,dump
from candidates.structured_imm.adapter import build_model,prepare


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['joint','noise','transition'],required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--updates',type=int);ap.add_argument('--output',type=str);a=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    out=RUN/f'{a.method}_seed{a.seed}' if a.output is None else __import__('pathlib').Path(a.output)
    out.mkdir(parents=True,exist_ok=False);start=time.time()
    try:
        cache=torch.load(CACHE,map_location='cpu',weights_only=False);spec=cache['spec'];pos=list(spec.position);vel=[i for i in range(spec.h.shape[1]) if i not in pos]
        cfg=dict(hidden=CONFIG['hidden'],learn_noise=a.method in ['noise','joint'],learn_transition=a.method in ['transition','joint'])
        net,unit=build_model(spec,cfg);net=net.to(device='cuda',dtype=torch.float32)
        trainx=torch.tensor(np.stack([r['x'] for r in cache['train']]),dtype=torch.float32,device='cuda')
        trainy=torch.tensor(np.stack([r['y'] for r in cache['train']]),dtype=torch.float32,device='cuda')
        vy=torch.tensor(np.stack([r['y'][:CONFIG['validation_frames']] for r in cache['validation']]),dtype=torch.float32,device='cuda')
        vx=torch.tensor(np.stack([r['x'][:CONFIG['validation_frames']] for r in cache['validation']]),dtype=torch.float32,device='cuda')
        vyn,_,vo=prepare(vy,net.H,pos,unit)
        scale=torch.std(trainx[:,:,vel].reshape(-1,len(vel)),dim=0).clamp_min(.001)/unit
        optimizer=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=CONFIG['learning_rate']);history=[];best=float('inf');beststep=None;recent=[]
        steps=a.updates or CONFIG['updates']
        provenance=dict(architecture='structured_imm_v1',model_config=cfg,method=a.method,seed=a.seed,unit=unit,
            training_config=CONFIG,cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),test_evaluated=False,
            trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),velocity_loss_scale=scale.cpu().tolist())
        dump(out/'protocol.json',provenance)
        def record(step,loss=None,components=None):
            nonlocal best,beststep
            net.eval()
            with torch.inference_mode():
                estimate,_,diag=net.rollout(vyn);estimate=estimate*unit+vo
                per=(estimate[:,2:,pos]-vx[:,2:,pos]).square().sum(-1).mean(-1).sqrt()
                finite=bool(torch.isfinite(estimate).all() and torch.isfinite(diag['covariance']).all())
                value=float(per.mean()) if finite else None
            row=dict(step=step,loss=loss,components=components,validation_rmse_m=value,
                per_trajectory_rmse_m=per.cpu().tolist() if finite else None,seconds=time.time()-start)
            history.append(row)
            if value is not None and value<best:
                best=value;beststep=step
                torch.save(dict(**provenance,state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                    selected_step=step,validation_rmse_m=value),out/'weights.pt')
            dump(out/'training.json',dict(**provenance,history=history,best_step=beststep,completed_updates=step,
                training_finished=False,convergence='not_reviewed',seconds=time.time()-start))
            print(a.method,a.seed,row,flush=True);net.train()
        record(0)
        for step in range(steps):
            length=next(c['length'] for c in CONFIG['curriculum'] if step<c['until'])+CONFIG['warmup']
            ids=torch.tensor(rng.integers(0,len(trainx),CONFIG['batch']),device='cuda');beg=torch.tensor(rng.integers(0,trainx.shape[1]-length+1,CONFIG['batch']),device='cuda')
            times=beg[:,None]+torch.arange(length,device='cuda')[None]
            x=trainx[ids[:,None],times];y=trainy[ids[:,None],times]
            yn,xn,_=prepare(y,net.H,pos,unit,x=x);estimate,_,diag=net.rollout(yn)
            burn=CONFIG['warmup'];err=estimate[:,burn:]-xn[:,burn:]
            lp=err[:,:,pos].square().mean();lv=(err[:,:,vel]/scale).square().mean()
            nll=diag['predictive_nll'][:,burn-2:].mean();reg=diag['modulation'][:,burn-2:].square().mean()
            loss=lp+CONFIG['velocity_weight']*lv+CONFIG['predictive_nll_weight']*nll+CONFIG['modulation_regularization']*reg
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at update {step+1}')
            optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG['gradient_clip'])
            if not torch.isfinite(norm):raise FloatingPointError(f'Nonfinite gradient at update {step+1}')
            optimizer.step();recent.append([float(loss.detach()),float(lp.detach()),float(lv.detach()),float(nll.detach()),float(reg.detach())])
            if (step+1)%CONFIG['validation_every']==0 or step+1==steps:
                avg=np.mean(recent,axis=0);record(step+1,float(avg[0]),dict(position=float(avg[1]),velocity=float(avg[2]),predictive_nll=float(avg[3]),regularization=float(avg[4]),averaged_updates=len(recent)))
                recent=[]
        # The selected checkpoint may remain step 0 if training has no benefit.
        # Never discard that baseline or silently select the final update.
        last=__import__('json').loads((out/'training.json').read_text());last['training_finished']=True;dump(out/'training.json',last)
        (out/'COMPLETE').write_text('Training budget finished; convergence and benefit still require review.\n')
    except Exception as e:
        dump(out/'FAILURE.json',dict(reason=repr(e),seconds=time.time()-start));raise


if __name__=='__main__':main()
