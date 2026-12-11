"""Train same architecture per original dataset, using train/validation only."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from joint_qr_bench.data import load
from joint_qr_bench.model import QRNet,rollout
from revision.run_benchmark import observation


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cvct','rml','mujoco'],required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);spec,tr,val,_,meta=load(a.dataset,a.artifact);device='cuda:0';config=dict(m=spec.h.shape[0],n=len(spec.a),dynamic_indices=meta['dynamic_indices'],dynamic_scale=meta['dynamic_scale']);net=QRNet(**config).to(device);opt=torch.optim.Adam(net.parameters(),lr=3e-4);history=[];started=time.perf_counter();pos=list(spec.position);obs=spec.h.shape[0];initpinv=np.linalg.pinv(spec.h);measurement_indices=np.argmax(abs(spec.h[:,pos]),axis=0);denom=float(np.diag(spec.r)[measurement_indices].sum());std0=np.sqrt(np.diag(spec.r));T=max(min(len(r['x']),600) for r in val);ys=np.zeros((len(val),T,obs));truth=np.zeros((len(val),T,len(pos)));lengths=[]
    for i,r in enumerate(val):
        short=dict(r,x=r['x'][:600]);y=observation(short,spec,31000+i);n=len(y);ys[i,:n]=y;ys[i,n:]=y[-1];truth[i,:n]=short['x'][:,pos];truth[i,n:]=truth[i,n-1];lengths.append(n)
    vy=torch.as_tensor(ys,dtype=torch.float32,device=device)
    def validate():
        net.eval()
        with torch.no_grad():est=rollout(vy,spec,net)[0].cpu().numpy()
        return float(np.mean([np.sqrt(np.mean(np.sum((est[i,2:n][:,pos]-truth[i,2:n])**2,axis=1))) for i,n in enumerate(lengths)]))
    best=validate();initial=best;best_step=0;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};history.append(dict(step=0,validation_rmse_m=best));print(a.dataset,a.seed,'BASE',initial,flush=True)
    protocol=json.loads(Path(__file__).with_name('protocol.json').read_text())
    def save():
        torch.save(dict(state=state,config=config,dataset=a.dataset,seed=a.seed,best_step=best_step,validation_rmse_m=best,protocol=protocol),a.output/'weights.pt');(a.output/'training.json').write_text(json.dumps(dict(dataset=a.dataset,seed=a.seed,config=config,selected_step=best_step,baseline_validation_rmse_m=initial,best_validation_rmse_m=best,history=history,seconds=time.perf_counter()-started,protocol=protocol,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('model.py')]}),indent=2)+'\n')
    save()
    for step in range(a.steps):
        xs=[]
        for i in rng.integers(0,len(tr),16):
            x=tr[i]['x'];begin=int(rng.integers(0,len(x)-64+1));xs.append(x[begin:begin+64])
        x=np.stack(xs);factors=np.exp(rng.uniform(np.log(.16),np.log(4),(16,2)));factor=np.repeat(factors[:,0,None],64,axis=1);change=rng.random(16)<.5;factor[change,32:]=factors[change,1,None];y=x@spec.h.T+rng.normal(size=(16,64,obs))*std0[None,None,:]*np.sqrt(factor)[:,:,None];net.train();est,_,_,lr,lq=rollout(torch.as_tensor(y,dtype=torch.float32,device=device),spec,net);target=torch.as_tensor(x[:,:,pos],dtype=torch.float32,device=device);rtarget=torch.as_tensor(np.log(factor),dtype=torch.float32,device=device)
        loss=(est[:,8:][:,:,pos]-target[:,8:]).square().sum(-1).mean()/denom+.01*(lr[:,8:]-rtarget[:,8:,None]).square().mean()+.0001*lq[:,8:].square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; preserve baseline and mark failed training')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if (step+1)%100==0 or step+1==a.steps:
            v=validate();entry=dict(step=step+1,loss=float(loss.detach()),validation_rmse_m=v,relative_validation=v/initial,seconds=time.perf_counter()-started);history.append(entry);print(a.dataset,a.seed,entry,flush=True)
            if np.isfinite(v) and v<best:best=v;best_step=step+1;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            save()
    (a.output/'COMPLETE').write_text('Training complete; checkpoint selected by validation only.\n')
if __name__=='__main__':main()
