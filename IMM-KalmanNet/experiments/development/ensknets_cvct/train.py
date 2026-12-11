"""Independent matched-data EnsKNets development. No test data accessed."""
import argparse,hashlib,json,math,time
import numpy as np
import torch
from common import CONFIG,CACHE,RUN,reference,dump
from model import CVCTFusion,expert_rollout,objective
from candidates.structured_imm.adapter import prepare
from cvct_core import gen_switching_traj


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=str);a=p.parse_args()
    from pathlib import Path
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);out=Path(a.output) if a.output else RUN/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=False);start=time.time()
    try:
        cache=torch.load(CACHE,map_location='cpu',weights_only=False);spec=cache['spec'];unit=float(np.sqrt(np.exp(np.log(np.diag(spec.r)).mean())));pos=list(spec.position);data={};protocol=dict(config=CONFIG,seed=a.seed,smoke=a.smoke,cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),test_evaluated=False)
        dump(out/'protocol.json',protocol)
        for split,seedbase in [('train',40000),('validation',50000)]:
            records=cache[split];modes=[]
            for i,r in enumerate(records):
                x,_,mode,*_=gen_switching_traj(list(spec.a),[spec.h]*len(spec.a),len(r['x']),np.random.default_rng(seedbase+i))
                np.testing.assert_allclose(x.T,r['x'],atol=1e-10,rtol=1e-10);modes.append(mode)
            y=torch.tensor(np.stack([r['y'] for r in records]),dtype=torch.float32,device='cuda');x=torch.tensor(np.stack([r['x'] for r in records]),dtype=torch.float32,device='cuda');H=torch.tensor(spec.h,dtype=torch.float32,device='cuda')
            yn,xn,offset=prepare(y,H,pos,unit,x=x);data[split]=dict(y=yn,x=xn,offset=offset,rawx=x,mode=torch.tensor(np.stack(modes),dtype=torch.long,device='cuda'))
        tr,va=data['train'],data['validation'];experts=[]
        def rmse(est,truth):return float((est[:,2:,pos]-truth[:,2:,pos]).square().sum(-1).mean(-1).sqrt().mean()*unit)
        for i in range(2):
            net=reference.GainExpert(spec.a[i],spec.h,spec.q/unit**2,spec.r/unit**2).cuda();opt=torch.optim.AdamW(net.parameters(),lr=CONFIG['learning_rate_expert'],weight_decay=CONFIG['weight_decay']);folder=out/f'expert{i}';folder.mkdir();history=[];best=float('inf');steps=2 if a.smoke else CONFIG['expert_updates']
            def checkpoint(step,loss=None):
                nonlocal best
                net.eval()
                with torch.inference_mode():
                    est,_,_=expert_rollout(net,va['y'][:,:600],unit);value=rmse(est,va['x'][:,:600])
                history.append(dict(step=step,loss=loss,validation_rmse_m=value,seconds=time.time()-start))
                if value<best:best=value;torch.save({k:v.detach().cpu().clone() for k,v in net.state_dict().items()},folder/'weights.pt')
                dump(folder/'training.json',dict(history=history,finished=False));print(f'expert{i}',history[-1],flush=True);net.train()
            checkpoint(0)
            for step in range(steps):
                T=next(c['length'] for c in CONFIG['curriculum'] if step<c['until']);ids=torch.tensor(rng.integers(0,20,16),device='cuda');beg=torch.tensor(rng.integers(0,tr['y'].shape[1]-T+1,16),device='cuda');times=beg[:,None]+torch.arange(T,device='cuda')[None]
                y=tr['y'][ids[:,None],times];x=tr['x'][ids[:,None],times];est,_,_=expert_rollout(net,y,unit);loss=(est[:,8:]-x[:,8:]).square().sum(-1).mean()
                if not torch.isfinite(loss):raise FloatingPointError('expert loss')
                opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),10)
                if not torch.isfinite(g):raise FloatingPointError('expert gradient')
                opt.step()
                if (step+1)%100==0 or step+1==steps:checkpoint(step+1,float(loss.detach()))
            net.load_state_dict(torch.load(folder/'weights.pt',map_location='cuda',weights_only=True));net.eval()
            for par in net.parameters():par.requires_grad_(False)
            experts.append(net);d=json.loads((folder/'training.json').read_text());d['finished']=True;dump(folder/'training.json',d)
        bank={}
        with torch.inference_mode():
            for split,d in data.items():bank[split]=torch.stack([expert_rollout(net,d['y'],unit)[0] for net in experts],2)
        bank={k:v.clone() for k,v in bank.items()};baseline=(bank['train'].mean(2)[:,8:]-tr['x'][:,8:]).square().sum(-1).mean().detach()
        model=CVCTFusion().cuda();opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate_fusion'],weight_decay=CONFIG['weight_decay']);history=[];best=float('inf');steps=2 if a.smoke else CONFIG['fusion_updates']
        def checkpoint(step,loss=None):
            nonlocal best
            model.eval()
            with torch.inference_mode():est,_=model(bank['validation'][:,:600],va['y'][:,:600]);value=rmse(est,va['x'][:,:600])
            history.append(dict(step=step,loss=loss,validation_rmse_m=value,seconds=time.time()-start))
            if value<best:
                best=value;torch.save(dict(architecture='ensknets_cvct_2model_adaptation',state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},selected_step=step,validation_rmse_m=value,protocol=protocol),out/'weights.pt')
            dump(out/'training.json',dict(history=history,finished=False));print('fusion',history[-1],flush=True);model.train()
        checkpoint(0)
        for step in range(steps):
            T=next(c['length'] for c in CONFIG['curriculum'] if step<c['until']);ids=torch.tensor(rng.integers(0,20,16),device='cuda');beg=torch.tensor(rng.integers(0,tr['y'].shape[1]-T+1,16),device='cuda');times=beg[:,None]+torch.arange(T,device='cuda')[None]
            # Cached experts preserve their continuous causal filtering history;
            # only fusion LSTMs restart per sampled training window.
            e=bank['train'][ids[:,None],times];y=tr['y'][ids[:,None],times];x=tr['x'][ids[:,None],times];labels=tr['mode'][ids[:,None],times]
            est,logits=model(e,y);loss=objective(est,x,logits,labels,baseline)
            if not torch.isfinite(loss):raise FloatingPointError('fusion loss')
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            if not torch.isfinite(g):raise FloatingPointError('fusion gradient')
            opt.step()
            if (step+1)%100==0 or step+1==steps:checkpoint(step+1,float(loss.detach()))
        ck=torch.load(out/'weights.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['state']);model.eval()
        with torch.inference_mode():
            est,logits=model(bank['validation'],va['y']);rows=[]
            for i in range(8):
                row=dict(trajectory=i)
                for T in [600,2500]:row[f'rmse_{T}_m']=float((est[i,2:T,pos]-va['x'][i,2:T,pos]).square().sum(-1).mean().sqrt()*unit)
                rows.append(row)
            accuracy=float((logits[:,2:].argmax(-1)==va['mode'][:,2:]).float().mean())
        dump(out/'full_validation.json',dict(scope='same 8 CVCT validation trajectories, no test evaluation',mean_rmse_600_m=float(np.mean([r['rmse_600_m'] for r in rows])),mean_rmse_2500_m=float(np.mean([r['rmse_2500_m'] for r in rows])),mode_accuracy=accuracy,selected_step=ck['selected_step'],rows=rows,seconds=time.time()-start))
        d=json.loads((out/'training.json').read_text());d['finished']=True;dump(out/'training.json',d);(out/'COMPLETE').write_text('Matched-data development adaptation, not original radar reproduction.\n')
    except Exception as e:dump(out/'FAILURE.json',dict(reason=repr(e),seconds=time.time()-start));raise


if __name__=='__main__':main()
