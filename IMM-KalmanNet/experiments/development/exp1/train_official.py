"""Official networks in reversible training-derived coordinates; validation only."""
import argparse,json,time,torch,numpy as np
from common import RUN,SUITE,CONFIG,dump
from adapters.official import KalmanNet,SplitKalmanNet
from training_objectives import split_state_loss,SPLIT_OBJECTIVE_VERSION


def transform(A,H,records,R):
    obs=np.sqrt(np.diag(R));scale=np.full(A.shape[0],float(np.exp(np.log(obs).mean())))
    for j in range(len(H)):scale[np.argmax(abs(H[j]))]=obs[j]
    return A*scale[None,:]/scale[:,None],H*scale[None,:]/obs[:,None],scale,obs


def prepare(y,x,H,position,scale,obs):
    offset=np.zeros((len(y),1,H.shape[1]));offset[:,:,list(position)]=(y[:,:1]@np.linalg.pinv(H).T)[:,:,list(position)]
    return (y-offset@H.T)/obs,None if x is None else (x-offset)/scale,offset


def training_loss(method,estimate,target,position):
    if method=='knet':return (estimate[:,8:][:,:,position]-target[:,8:][:,:,position]).square().mean()
    # Split detaches the posterior between timesteps, as the official code does.
    # Position-only loss would leave velocity-gain output rows unsupervised.
    return split_state_loss(estimate,target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=['knet','split']);p.add_argument('--seed',required=True,type=int);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    cache=torch.load(RUN/'training_cache.pt',map_location='cpu',weights_only=False);spec=cache['spec'];selection=json.loads((SUITE/'releases/pilot_20261211/cvct_selection.json').read_text());A=np.asarray(selection['A']);H=spec.h
    An,Hn,scale,obs=transform(A,H,cache['train'],spec.r);net={'knet':KalmanNet,'split':SplitKalmanNet}[a.method](An,Hn,'cuda');assert next(net.parameters()).is_cuda
    lr=CONFIG['official_learning_rates'][a.method];opts=[torch.optim.Adam(net.parameters(),lr=lr,weight_decay=.0001)] if a.method=='knet' else [torch.optim.Adam(g,lr=lr) for g in net.groups()]
    out=RUN/f'{a.method}_seed{a.seed}';out.mkdir(exist_ok=False);best=float('inf');beststep=None;history=[];started=time.time();pos=list(spec.position)
    def validate():
        values=[];net.eval()
        with torch.no_grad():
            for r in cache['validation']:
                y=r['y'][None,:600];yn,_,offset=prepare(y,None,H,pos,scale,obs);est=net.rollout(torch.tensor(yn,dtype=torch.float32,device='cuda')).cpu().numpy()[0]*scale+offset[0]
                values.append(float(np.sqrt(np.mean(np.sum((est[2:,pos]-r['x'][2:len(est),pos])**2,axis=1)))))
        return float(np.mean(values))
    def checkpoint(step,loss=None):
        nonlocal best,beststep
        v=validate();entry=dict(step=step,loss=loss,validation_position_rmse_m=v if np.isfinite(v) else None,seconds=time.time()-started);history.append(entry);print(a.method,a.seed,entry,flush=True)
        if np.isfinite(v) and v<best:
            best=v;beststep=step;torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},dataset='cvct',method=a.method,seed=a.seed,A=An,H=Hn,state_scale=scale,observation_scale=obs,selected_step=step,validation_rmse_m=v,coordinate_transform='reversible; training statistics only'),out/'weights.pt')
        dump(out/'training.json',dict(method=a.method,seed=a.seed,stage='development only, no test evaluation',history=history,best_step=beststep,learning_rate=lr,sequence=CONFIG['official_sequence'],coordinate_transform=dict(state_scale=scale.tolist(),observation_scale=obs.tolist()),equations='official unchanged',loss_coordinates='all state coordinates for Split; position for KNet',validation_execution='GPU FP32 single trajectory; first600 samples'))
    checkpoint(0)
    for step in range(CONFIG['official_updates']):
        xx=[];yy=[];T=next(c['length'] for c in CONFIG['official_curriculum'] if step<c['until'])
        for i in rng.integers(0,len(cache['train']),CONFIG['official_batch']):
            r=cache['train'][i];begin=int(rng.integers(0,len(r['x'])-T+1));xx.append(r['x'][begin:begin+T]);yy.append(r['y'][begin:begin+T])
        yn,xn,_=prepare(np.stack(yy),np.stack(xx),H,pos,scale,obs);net.train();est=net.rollout(torch.tensor(yn,dtype=torch.float32,device='cuda'));target=torch.tensor(xn,dtype=torch.float32,device='cuda')
        loss=training_loss(a.method,est,target,pos)
        if not torch.isfinite(loss):dump(out/'FAILURE.json',dict(step=step+1,reason='nonfinite loss'));return
        opt=opts[step%len(opts)];opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),10)
        if not torch.isfinite(norm):dump(out/'FAILURE.json',dict(step=step+1,reason='nonfinite gradient'));return
        opt.step()
        if (step+1)%100==0:checkpoint(step+1,float(loss.detach()))
    if beststep is None:dump(out/'FAILURE.json',dict(reason='No finite validation checkpoint'));return
    (out/'COMPLETE').write_text('Development convergence run complete; no test evaluated.\n')
if __name__=='__main__':main()
