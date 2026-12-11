"""Two-stage paper-style reimplementation, standalone from IMM-KN experiments.
Default pilot is smaller regenerated data, NOT a numerical paper reproduction.
Use --profile paper_settings for published counts/epochs; original author data is
not public. Every assumption is recorded in protocol.json and README.md.
"""
import argparse,hashlib,json,math,os,subprocess,time
from pathlib import Path
import numpy as np
import torch
from data import generate,models
from model import GainExpert,Ensemble,multitask_loss
HERE=Path(__file__).resolve().parent


def dump(path,d):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def scores(est,x,prob=None,labels=None,burn=10):
    e=est[:,burn:]-x[:,burn:]
    if not torch.isfinite(e).all():raise FloatingPointError('Nonfinite estimates')
    pos=e[:,:,[0,2]].square().sum(-1).mean(-1).sqrt();vel=e[:,:,[1,3]].square().sum(-1).mean(-1).sqrt()
    result=dict(mean_position_rmse_m=float(pos.mean()),mean_velocity_rmse_mps=float(vel.mean()),
        per_trajectory_position_rmse_m=pos.cpu().tolist(),per_trajectory_velocity_rmse_mps=vel.cpu().tolist(),
        mean_position_coordinate_rmse_m=float(pos.mean()/math.sqrt(2)),mean_velocity_coordinate_rmse_mps=float(vel.mean()/math.sqrt(2)),
        mean_all_coordinate_rmse=float(e.square().mean((1,2)).sqrt().mean()))
    if prob is not None:result['mode_accuracy']=float((prob[:,burn:].argmax(-1)==labels[:,burn:]).float().mean())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=['smoke','pilot','paper_settings'],default='pilot');p.add_argument('--seed',type=int,default=17)
    p.add_argument('--device',default='cuda');p.add_argument('--output',type=Path)
    p.add_argument('--attention',choices=['paper_positive_nis','negative_half_nis'],default='paper_positive_nis')
    p.add_argument('--literal-ct',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    protocol=json.loads((HERE/'protocol.json').read_text());cfg=protocol['profiles'][a.profile]
    out=a.output or HERE/'runs'/f'{a.profile}_{a.attention}_seed{a.seed}_20261211'
    out.mkdir(parents=True,exist_ok=False);started=time.time();status=dict(pid=os.getpid(),phase='generating train/validation data',profile=a.profile,test_evaluated=False,seed=a.seed)
    dump(out/'status.json',status)
    provenance=dict(protocol=protocol,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE).decode().strip(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},
        training_data='regenerated published-range radar data, not author data',test_evaluated=False)
    dump(out/'source.json',provenance)
    try:
        raw={}
        for split in ['train','validation']:
            def progress(done,total):
                status.update(generating_split=split,generated=done,total=total);dump(out/'status.json',status)
            raw[split]=generate(cfg[split],split,cfg['frames'],a.seed,literal=a.literal_ct,progress=progress)
        for split,d in raw.items():np.savez_compressed(out/f'{split}_data.npz',x=d['x'],y=d['y'],mode=d['mode'],parameters=d['parameters'])
        unit=protocol['unit_scale'];datasets={}
        for split,d in raw.items():datasets[split]={k:(torch.tensor(d[k],device=a.device,dtype=torch.long) if k=='mode' else torch.tensor(d[k],device=a.device,dtype=torch.float32)/unit) for k in ['x','y','mode']}
        A,H,G=models(a.literal_ct);Q=(G@G.T)*protocol['nominal_sigma_q']**2/unit**2;R=np.eye(2)*protocol['nominal_sigma_r']**2/unit**2
        experts=[];histories={};val=datasets['validation'];train=datasets['train'];batch=protocol['expert_batch']
        for i,name in enumerate(['CV','CTmax','CTmin']):
            torch.manual_seed(a.seed+i);net=GainExpert(A[i],H,Q,R,hidden=protocol['expert_hidden'],fc1=protocol['expert_fc1'],fc2=protocol['expert_fc2']).to(a.device)
            opt=torch.optim.AdamW(net.parameters(),lr=protocol['expert_lr'],weight_decay=protocol['weight_decay']);history=[];best=float('inf');folder=out/name;folder.mkdir()
            def validate_expert(epoch,loss=None):
                nonlocal best
                net.eval();values=[]
                with torch.inference_mode():
                    for start in range(0,len(val['y']),batch):
                        xx,_,_=net.rollout(val['y'][start:start+batch]);err=(xx[:,10:]-val['x'][start:start+batch,10:]).square().sum(-1).mean(-1);values.extend(err.cpu().tolist())
                value=float(np.mean(values));row=dict(epoch=epoch,loss=loss,validation_state_mse=value,seconds=time.time()-started);history.append(row)
                if math.isfinite(value) and value<best:
                    best=value;torch.save({k:v.detach().cpu().clone() for k,v in net.state_dict().items()},folder/'weights.pt')
                dump(folder/'training.json',dict(history=history,selection='validation full-state MSE',expert=i,finished=False));print(name,row,flush=True);net.train()
                status.update(phase=f'pretraining {name}',epoch=epoch,expert=i);dump(out/'status.json',status)
            validate_expert(0)
            for epoch in range(cfg['expert_epochs']):
                order=rng.permutation(len(train['y']));losses=[];net.train()
                for start in range(0,len(order),batch):
                    ids=torch.tensor(order[start:start+batch],device=a.device);est,_,_=net.rollout(train['y'][ids]);loss=(est[:,10:]-train['x'][ids,10:]).square().sum(-1).mean()
                    if not torch.isfinite(loss):raise FloatingPointError(f'{name}: nonfinite loss')
                    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),10)
                    if not torch.isfinite(norm):raise FloatingPointError(f'{name}: nonfinite gradient')
                    opt.step();losses.append(float(loss.detach()))
                    if (start//batch)%20==0:
                        status.update(phase=f'pretraining {name}',epoch=epoch+1,batch=start//batch+1,batches=math.ceil(len(order)/batch),latest_train_loss=float(loss.detach()),seconds=time.time()-started);dump(out/'status.json',status)
                validate_expert(epoch+1,float(np.mean(losses)))
            net.load_state_dict(torch.load(folder/'weights.pt',map_location=a.device,weights_only=True));net.eval()
            for param in net.parameters():param.requires_grad_(False)
            experts.append(net);(folder/'COMPLETE').write_text('Expert pretraining budget finished; selected by full-state validation MSE.\n')
            d=json.loads((folder/'training.json').read_text());d['finished']=True;dump(folder/'training.json',d)
        status['phase']='caching frozen experts';dump(out/'status.json',status);cache={}
        with torch.inference_mode():
            for split,d in datasets.items():
                pieces=[]
                for start in range(0,len(d['y']),batch):
                    ys=d['y'][start:start+batch];outputs=[net.rollout(ys) for net in experts]
                    pieces.append(dict(experts=torch.stack([z[0] for z in outputs],2),innovation=torch.stack([z[1] for z in outputs],2),covariance=torch.stack([z[2] for z in outputs],2)))
                cache[split]={key:torch.cat([z[key] for z in pieces]) for key in pieces[0]}
                # Copy outside inference mode before fusion backprop uses these tensors.
                torch.save({k:v.cpu() for k,v in cache[split].items()},out/f'{split}_expert_cache.pt')
        cache={split:{k:v.clone() for k,v in d.items()} for split,d in cache.items()}
        baseline_mse=float((cache['train']['experts'].mean(2)[:,10:]-train['x'][:,10:]).square().sum(-1).mean())
        if not math.isfinite(baseline_mse) or baseline_mse<=0:raise FloatingPointError('Invalid loss normalization baseline')
        dump(out/'loss_normalization.json',dict(train_uniform_expert_state_mse=baseline_mse,uniform_ce=math.log(3),fit_split='train only'))
        rows=[]
        baseline=scores(cache['validation']['experts'].mean(2)*unit,val['x']*unit)
        rows.append(dict(method='AvgKalmanNets',**baseline));dump(out/'validation.json',dict(scope='validation only; regenerated data pilot',rows=rows))
        for kind in ['plain','attention']:
            torch.manual_seed(a.seed);net=Ensemble(kind=kind,attention=a.attention).to(a.device);folder=out/kind;folder.mkdir();history=[];best=float('inf');batch=128
            opt=torch.optim.AdamW(net.parameters(),lr=protocol['fusion_lr'],weight_decay=protocol['weight_decay'])
            def validate_fusion(epoch,loss=None):
                nonlocal best
                net.eval();losses=[];estimates=[];probs=[]
                with torch.inference_mode():
                    for start in range(0,len(val['y']),batch):
                        sl=slice(start,start+batch);v=cache['validation'];est,d=net(v['experts'][sl],val['y'][sl],v['innovation'][sl],v['covariance'][sl])
                        l,_,_=multitask_loss(est,val['x'][sl],d['logits'],val['mode'][sl],baseline_mse);losses.append((float(l),len(est)));estimates.append(est);probs.append(d['probability'])
                    value=sum(v*n for v,n in losses)/sum(n for _,n in losses);metric=scores(torch.cat(estimates)*unit,val['x']*unit,torch.cat(probs),val['mode'])
                row=dict(epoch=epoch,loss=loss,validation_loss=value,position_rmse_m=metric['mean_position_rmse_m'],velocity_rmse_mps=metric['mean_velocity_rmse_mps'],mode_accuracy=metric['mode_accuracy'],seconds=time.time()-started);history.append(row)
                if value<best:
                    best=value;torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},kind=kind,attention=a.attention,epoch=epoch),folder/'weights.pt');dump(folder/'selected_validation.json',dict(epoch=epoch,**metric))
                dump(folder/'training.json',dict(history=history,selection='normalized multitask validation loss',finished=False));print(kind,row,flush=True);net.train()
                status.update(phase=f'training {kind} fusion',epoch=epoch);dump(out/'status.json',status)
            validate_fusion(0)
            for epoch in range(cfg['fusion_epochs']):
                net.train();losses=[];order=rng.permutation(len(train['y']))
                for start in range(0,len(order),batch):
                    ids=torch.tensor(order[start:start+batch],device=a.device);c=cache['train'];est,d=net(c['experts'][ids],train['y'][ids],c['innovation'][ids],c['covariance'][ids]);loss,_,_=multitask_loss(est,train['x'][ids],d['logits'],train['mode'][ids],baseline_mse)
                    if not torch.isfinite(loss):raise FloatingPointError(f'{kind}: nonfinite loss')
                    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),10)
                    if not torch.isfinite(norm):raise FloatingPointError(f'{kind}: nonfinite gradient')
                    opt.step();losses.append(float(loss.detach()))
                validate_fusion(epoch+1,float(np.mean(losses)))
            metric=json.loads((folder/'selected_validation.json').read_text());rows.append(dict(method='EnsKNets' if kind=='plain' else 'AttEnsKNets_printed_positive_NIS' if a.attention=='paper_positive_nis' else 'AttEnsKNets_negative_NIS_interpretation',**metric))
            dump(out/'validation.json',dict(scope='validation only; regenerated data, not paper numerical reproduction',rows=rows));(folder/'COMPLETE').write_text('Fusion training budget completed.\n')
            d=json.loads((folder/'training.json').read_text());d['finished']=True;dump(folder/'training.json',d)
        status.update(phase='complete',seconds=time.time()-started);dump(out/'status.json',status);(out/'COMPLETE').write_text('Reimplementation run complete; not a numerical paper reproduction.\n')
    except Exception as e:
        dump(out/'FAILURE.json',dict(reason=repr(e),seconds=time.time()-started));status.update(phase='failed',reason=repr(e));dump(out/'status.json',status);raise


if __name__=='__main__':main()
