"""Reproduce original internal-parameter heads; no architecture substitution."""
import argparse,time,torch,numpy as np
from common import RUN,CONFIG,dump
from function import GRUModelQ,GRUModelP,GRUModelS,Modelmu
from revision.train_causal import windows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--window',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    cache=torch.load(RUN/'training_cache.pt',map_location='cpu',weights_only=False);out=RUN/f'original_window{a.window}_seed{a.seed}';out.mkdir(exist_ok=False);entries={};start=time.time()
    for key in cache['train'][0]['features']:
        length=1 if key=='mu' else a.window;flat=np.concatenate([r['features'][key] for r in cache['train']]);mean=flat.mean(0);std=np.maximum(flat.std(0),1e-6)
        tx=np.concatenate([windows((r['features'][key]-mean)/std,length) for r in cache['train']]);ty=np.concatenate([r['labels'][key] for r in cache['train']]);vx=np.concatenate([windows((r['features'][key]-mean)/std,length) for r in cache['validation']]);vy=np.concatenate([r['labels'][key] for r in cache['validation']]);scale=max(float(np.sqrt(np.mean(ty**2))),1e-8)
        ii=rng.choice(len(vx),min(2048,len(vx)),replace=False);vx=vx[ii];vy=vy[ii]
        tx=torch.tensor(tx,dtype=torch.float32,device='cuda');ty=torch.tensor(ty/scale,dtype=torch.float32,device='cuda');vx=torch.tensor(vx,dtype=torch.float32,device='cuda');vy=torch.tensor(vy/scale,dtype=torch.float32,device='cuda')
        ins,outs=tx.shape[2],ty.shape[1];cls=Modelmu if key=='mu' else GRUModelQ if key=='Q' else GRUModelP if key.startswith('P') else GRUModelS
        net=(cls(ins,outs) if key=='mu' else cls(ins,1,outs)).to('cuda');assert next(net.parameters()).is_cuda
        opt=torch.optim.Adam(net.parameters(),lr=.001);best=float('inf');best_step=0;state=None;history=[]
        for step in range(CONFIG['original_updates_per_head']):
            indices=torch.randint(len(tx),(min(256,len(tx)),),device='cuda');net.train();loss=(net(tx[indices])-ty[indices]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite original-head loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
            if (step+1)%100==0:
                net.eval()
                with torch.no_grad():v=sum(float((net(vx[j:j+256])-vy[j:j+256]).square().sum()) for j in range(0,len(vx),256))/vy.numel()
                history.append(dict(step=step+1,loss=float(loss.detach()),validation_loss=v));print(a.seed,a.window,key,history[-1],flush=True)
                if np.isfinite(v) and v<best:best=v;best_step=step+1;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if state is None:raise FloatingPointError('No finite checkpoint')
        entries[key]=dict(input=ins,output=outs,window=length,mean=mean,std=std,scale=scale,state=state,validation_loss=best,best_step=best_step,history=history)
        protocol=dict(dataset='cvct',family='legacy',seed=a.seed,include_covariance_context=True,window=a.window,teacher='original causal internal-moment targets',runtime_input='observations only',selection='development: per-head validation target MSE',test_evaluated=False)
        torch.save(dict(entries=entries,protocol=protocol),out/'weights.pt');dump(out/'training.json',dict(protocol=protocol,finished_heads=list(entries),seconds=time.time()-start,history={k:v['history'] for k,v in entries.items()}))
        del tx,ty,vx,vy,net,opt
    (out/'COMPLETE').write_text('Original-route training complete; not a final paper comparison.\n')
if __name__=='__main__':main()
