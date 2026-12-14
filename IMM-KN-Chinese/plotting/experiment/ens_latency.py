"""Run from 77e7746 core_matrix checkout, thread count one, taskset -c 4."""
from tasks.core_matrix.runner import load_task,build
import time,sys,csv,torch,numpy as np
from pathlib import Path
from torch.nn.functional import normalize
D=Path(sys.argv[1])
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def start(net,Y,unit):
    offset=Y[:,0];states=[];hidden=[];corr=[]
    for e in net.experts:
        x=(Y[:,1]-offset)/unit@e.H
        states.append(x);hidden.append(x.new_zeros(1,200));corr.append(torch.zeros_like(x))
    cs=ps=None
    def fuse(y):
        nonlocal cs,ps
        bank=torch.stack(states,1)
        d,cs=net.corrector(bank.flatten(1)[:,None],cs)
        logits,ps=net.classifier(y[:,None],ps)
        return (logits[:,0].softmax(-1)[...,None]*(bank+d.reshape_as(bank))).sum(1)
    for i in [0,1]:
        y=(Y[:,i]-offset)/unit
        for j,e in enumerate(net.experts):states[j]=y@e.H
        fuse(y)
    def step(y):
        obs=(y-offset)/unit
        for j,e in enumerate(net.experts):
            pred=states[j]@e.A.T
            v=obs-pred@e.H.T
            q=torch.cat([normalize(v,dim=-1),normalize(corr[j],dim=-1)],-1)
            hidden[j]=e.gru(e.embedding(q),hidden[j])
            corr[j]=(e.project(hidden[j]).reshape(1,4,2)@v[...,None]).squeeze(-1)
            states[j]=pred+corr[j]
        return fuse(obs)@net.experts[0].H.T*unit+offset
    return step
@torch.inference_mode()
def main():
    rows=[]
    for b in ['mujoco','cvct']:
        task=load_task(b)
        for s in [29,41,17]:
            j=b+str(s)
            while not (D/(j+'.json')).exists():time.sleep(2)
            Y=torch.tensor(np.load(D/(j+'.npz'))['y'][0],dtype=torch.float64)[None]
            net=build(task,'ensknets',seed=s).double().eval()
            net.load_state_dict(torch.load(D/(j+'.pt'),map_location='cpu',weights_only=True))
            ys=Y[:,2:].unbind(1)
            step=start(net,Y,task.unit)
            for y in ys[:100]:step(y)
            step=start(net,Y,task.unit);out=[]
            for i,y in enumerate(ys,2):
                t=time.perf_counter_ns()
                x=step(y)
                dt=time.perf_counter_ns()-t
                rows.append((b,'ensknets',s,i,dt));out.append(x)
            offset=Y[:,:1]
            ref=net((Y-offset)/task.unit,torch.ones(Y.shape[:2],dtype=torch.bool))[0][0,2:,[0,2]]*task.unit+offset[0]
            torch.testing.assert_close(torch.cat(out),ref,rtol=1e-8,atol=1e-8)
            print(j,len(out),np.mean([r[-1] for r in rows[-len(out):]])/1e6,flush=True)
    with (D/'ens_steps.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['dataset','method','run','frame','ns']);w.writerows(rows)
main()
