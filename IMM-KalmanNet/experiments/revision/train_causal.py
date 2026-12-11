"""Supervise internal Q/P/S and joint-mixing targets using causal IMM teachers.

Training data may use offline reference states to calibrate a trajectory-specific
teacher Q. Inference sees observations only. Validation selects checkpoints.
"""
import argparse,json,time,sys
from pathlib import Path
from dataclasses import replace
from collections import deque
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.consistent_imm import filter_imm,spd
from revision.run_benchmark import dataset,calibration,observation,reference_residuals
from function import GRUModelQ,GRUModelP,GRUModelS,Modelmu


def records(data,spec,seed):
    result=[]
    for i,r in enumerate(data):
        x=r['x'];res,_=reference_residuals(r,spec);q=spd(np.cov(res.T))
        rng=np.random.default_rng(seed+i);factor=rng.uniform(0,2) if spec.name=='rml' else rng.uniform(100/150,200/150) if spec.name=='cvct' else 1.
        y=x@spec.h.T+rng.multivariate_normal(np.zeros(len(spec.r)),spec.r*factor,size=len(x))
        f,l=filter_imm(y,replace(spec,q=q,r=spec.r*factor),collect=True);result.append((f,l))
    return result


def windows(x,length):
    return x[np.maximum(np.arange(len(x))[:,None]+np.arange(1-length,1),0)]


class Predictor:
    def __init__(self,bundle):
        self.entries={};self.buffers={};self.include_covariance_context=bundle['protocol'].get('include_covariance_context',False)
        for key,e in bundle['entries'].items():
            cls=Modelmu if key=='mu' else GRUModelQ if key=='Q' else GRUModelP if key.startswith('P') else GRUModelS
            net=cls(e['input'],e['output']) if key=='mu' else cls(e['input'],1,e['output']);net.load_state_dict(e['state']);net.eval();self.entries[key]=(net,e)
    def reset(self):self.buffers={}
    def __call__(self,key,feature):
        net,e=self.entries[key];q=self.buffers.setdefault(key,deque(maxlen=e['window']));q.append(np.asarray(feature))
        v=np.asarray([q[0]]*(e['window']-len(q))+list(q));v=(v-e['mean'])/e['std']
        with torch.inference_mode():return net(torch.as_tensor(v,dtype=torch.float32)[None]).numpy().ravel().astype(float)*e['scale']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['rml','cvct','mujoco','thor','thor_magni_robot'],required=True);ap.add_argument('--data',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--window',type=int,default=10);ap.add_argument('--seed',type=int,default=17);ap.add_argument('--device',default='cuda:0');ap.add_argument('--family',choices=['legacy','physical_heading'],default='legacy');a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    spec,train,val,_,source=dataset(a.dataset,a.data,1,a.family);spec=calibration(spec,train)
    tr=records(train,spec,21000);va=records(val,spec,31000);torch.manual_seed(a.seed);entries={};started=time.perf_counter()
    for key in tr[0][0]:
        window=1 if key=='mu' else a.window
        flat=np.concatenate([f[key] for f,l in tr]);mean=flat.mean(0);std=np.maximum(flat.std(0),1e-6)
        tx=np.concatenate([windows((f[key]-mean)/std,window) for f,l in tr]);ty=np.concatenate([l[key] for f,l in tr]);vx=np.concatenate([windows((f[key]-mean)/std,window) for f,l in va]);vy=np.concatenate([l[key] for f,l in va]);scale=max(float(np.sqrt(np.mean(ty**2))),1e-8)
        selection=rng.choice(len(vx),min(2048,len(vx)),replace=False);vx=vx[selection];vy=vy[selection]
        tx=torch.as_tensor(tx,dtype=torch.float32,device=a.device);ty=torch.as_tensor(ty/scale,dtype=torch.float32,device=a.device);vx=torch.as_tensor(vx,dtype=torch.float32,device=a.device);vy=torch.as_tensor(vy/scale,dtype=torch.float32,device=a.device)
        ins,outs=tx.shape[2],ty.shape[1];cls=Modelmu if key=='mu' else GRUModelQ if key=='Q' else GRUModelP if key.startswith('P') else GRUModelS
        net=(cls(ins,outs) if key=='mu' else cls(ins,1,outs)).to(a.device);optimizer=torch.optim.Adam(net.parameters(),lr=1e-3);best=float('inf');best_step=0;state=None;history=[]
        for step in range(a.steps):
            ii=torch.randint(len(tx),(min(256,len(tx)),),device=a.device);net.train();loss=(net(tx[ii])-ty[ii]).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optimizer.step()
            if (step+1)%100==0 or step==a.steps-1:
                net.eval()
                with torch.inference_mode():vl=sum(float((net(vx[j:j+256])-vy[j:j+256]).square().sum()) for j in range(0,len(vx),256))/vy.numel()
                history.append(dict(step=step+1,train_loss=float(loss),validation_loss=vl))
                if vl<best:best=vl;best_step=step+1;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        entries[key]=dict(input=ins,output=outs,window=window,mean=mean,std=std,scale=scale,state=state,validation_loss=best,best_step=best_step,parameter_count=sum(p.numel() for p in net.parameters()),history=history)
        print(f'{a.dataset} {key}: validation={best:.5g}, selected update={best_step}, window={window}',flush=True)
        del tx,ty,vx,vy,net,optimizer
    bundle=dict(entries=entries,protocol=dict(dataset=a.dataset,source=source,family=a.family,seed=a.seed,include_covariance_context=True,target_scaling='training RMS',steps=a.steps,window=a.window,device=a.device,teacher='causal analytic IMM; trajectory-specific offline residual Q; injected R known only to teacher',runtime_input='observations only; no true-state initialization; independent causal buffers',training_seconds=time.perf_counter()-started))
    torch.save(bundle,a.output/'weights.pt');(a.output/'training.json').write_text(json.dumps(dict(protocol=bundle['protocol'],networks={k:{t:v for t,v in e.items() if t not in ['state','mean','std']} for k,e in entries.items()}),indent=2))
if __name__=='__main__':main()
