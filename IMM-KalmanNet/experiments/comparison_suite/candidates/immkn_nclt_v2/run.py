"""Exploratory NCLT v2 train/evaluate; no manuscript or frozen assets modified."""
import argparse
from dataclasses import replace
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from .data import load, clip, predict
from .model import rollout, feature_sizes, make_net, load_bundle
from candidates.immkn_distill_ft_v1.model import Bundle, save_bundle


def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def call(record, spec, bundle=None, collect=False, adaptive=False, dtype=torch.float64):
    return rollout(record['y'],spec,bundle,learn_mix=bundle is not None,learn_cov=bundle is not None,
                   controls=record['controls'],collect=collect,adaptive=adaptive,dtype=dtype,
                   include_covariance_context=True)


def batches(records, frames, count=1):
    result=[]
    for r in records:
        valid=np.flatnonzero(np.isfinite(r['y']).all(-1)&(np.arange(len(r['y']))<=len(r['y'])-frames))
        if not len(valid): raise ValueError('Record too short')
        for j in np.linspace(0,len(valid)-1,count).astype(int): result.append(clip(r,int(valid[j]),frames))
    return result


def teacher(records,spec):
    y=np.stack([r['y'] for r in records]);u=np.stack([r['controls'] for r in records])
    with torch.inference_mode(): out=rollout(y,spec,controls=u,collect=True)
    # GPS dropout rows update neither recurrent hidden nor distillation loss.
    return out['features'],out['labels'],np.isfinite(y).all(-1)[:,2:]


def distill(records,validation,spec,a):
    started=time.time();tf,ty,mask=teacher(records,spec);vf,vy,vmask=teacher(validation,spec)
    print('Teacher collected',len(records),'train clips;',len(validation),'validation clips',flush=True)
    entries={};logs={};rng=np.random.default_rng(a.seed)
    for i,(key,(ins,outs)) in enumerate(feature_sizes(spec).items()):
        torch.manual_seed(a.seed+i)
        x=tf[key].float();y=ty[key].reshape(*ty[key].shape[:2],-1).float()
        v=vf[key].float();target=vy[key].reshape(*vy[key].shape[:2],-1).float()
        good=x[mask];mean=good.mean(0);std=good.std(0,unbiased=False).clamp_min(1e-6)
        scale=y[mask].square().mean().sqrt().clamp_min(1e-8)
        x=(x-mean)/std;v=(v-mean)/std;y=y/scale;target=target/scale
        net=make_net(key,ins,outs);opt=torch.optim.Adam(net.parameters(),lr=1e-3)
        def forward(x,active):
            if key=='mu': return net(x.reshape(-1,1,ins)).reshape(*x.shape[:2],outs)
            h=x.new_zeros(len(x),net.gru.hidden_size);out=[]
            for t in range(x.shape[1]):
                z,new=net(x[:,t],h);h=torch.where(active[:,t,None],new,h);out.append(z)
            return torch.stack(out,1)
        best=float('inf');state=None;hist=[]
        active=torch.tensor(mask);vactive=torch.tensor(vmask)
        for step in range(a.distill_steps+1):
            if step%getattr(a,"distill_eval_every",max(1,a.distill_steps//4))==0 or step==a.distill_steps:
                with torch.inference_mode(): score=float((forward(v,vactive)-target)[vactive].square().mean())
                hist.append(dict(step=step,validation_mse=score))
                if score<best:best=score;state=copy.deepcopy(net.state_dict())
            if step==a.distill_steps: break
            idx=rng.integers(0,len(x),a.batch);width=min(a.frames,x.shape[1]);s=int(rng.integers(0,x.shape[1]-width+1))
            xb=x[idx,s:s+width];yb=y[idx,s:s+width];mb=active[idx,s:s+width].clone();mb[:,:a.burn_in]=False
            if not mb.any(): continue
            pred=forward(xb,active[idx,s:s+width]);loss=(pred-yb)[mb].square().mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite distillation')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
        net.load_state_dict(state);net.eval()
        entries[key]=dict(net=net,window=1,input=ins,output=outs,mean=mean,std=std,scale=scale)
        logs[key]=dict(best_validation_mse=best,history=hist)
        print(key,'distillation validation',best,flush=True)
    bundle=Bundle(entries,dict(persistent_hidden=True,include_covariance_context=True,feature_version='v2',controlled_nclt=True))
    save_bundle(a.output/'distill.pt',bundle,dict(dataset='nclt',seed=a.seed,steps_per_head=a.distill_steps,seconds=time.time()-started))
    dump(a.output/'distill_log.json',logs)
    return bundle


def score(records,spec,bundle=None,adaptive=False):
    rows=[];examples=[]
    with torch.inference_mode():
        for r in records:
            start=time.time()
            try:
                out=call(r,spec,bundle,adaptive=adaptive);est=out['x'][0].numpy();error=est[2:,:2]-r['x'][2:,:2]
                if not np.isfinite(est).all():raise FloatingPointError('Nonfinite')
                row=dict(date=r['id'],rmse_position_m=float(np.sqrt(np.mean(np.sum(error**2,-1)))),peak_position_m=float(np.linalg.norm(error,axis=-1).max()),samples=len(est),failure=None)
                examples.append(dict(truth=r['x'],observations=r['y'],estimate=est,probability=out['u'][0].numpy()))
            except (RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                row=dict(date=r['id'],failure=str(exc),samples=len(r['y']));examples.append(None)
            row['seconds']=time.time()-start;rows.append(row)
    return dict(rows=rows,failed=sum(r['failure'] is not None for r in rows),
                mean_date_rmse_m=None if any(r['failure'] for r in rows) else float(np.mean([r['rmse_position_m'] for r in rows]))),examples


def finetune(train,validation,spec,bundle,a):
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed+1000)
    params=[p for e in bundle.entries.values() for p in e['net'].parameters()];opt=torch.optim.Adam(params,lr=3e-5)
    baseline,_=score(validation,spec,bundle);best=baseline['mean_date_rmse_m']
    if best is None: raise FloatingPointError('Distilled model failed validation')
    state={k:copy.deepcopy(e['net'].state_dict()) for k,e in bundle.entries.items()};best_step=0
    history=[dict(step=0,validation_rmse_m=best)]
    for step in range(1,a.updates+1):
        clips=[]
        for i in rng.integers(0,len(train),a.batch):
            r=train[i];length=len(r['y']);starts=np.flatnonzero(np.isfinite(r['y']).all(-1)&(np.arange(length)<=length-a.frames))
            clips.append(clip(r,int(rng.choice(starts)),a.frames))
        y=np.stack([r['y'] for r in clips]);u=np.stack([r['controls'] for r in clips]);truth=torch.tensor(np.stack([r['x'][:,:2] for r in clips]),dtype=torch.float32)
        out=rollout(y,spec,bundle,True,True,controls=u,dtype=torch.float32,include_covariance_context=True)
        loss=(out['x'][:,a.burn_in:,:2]-truth[:,a.burn_in:]).square().sum(-1).mean()/float(np.trace(spec.r))
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite finetune')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
        if step%a.eval_every==0 or step==a.updates:
            val,_=score(validation,spec,bundle);v=val['mean_date_rmse_m']
            history.append(dict(step=step,train_loss=float(loss.detach()),validation_rmse_m=v))
            if v is not None and v<best:
                best=v;best_step=step;state={k:copy.deepcopy(e['net'].state_dict()) for k,e in bundle.entries.items()}
            print('finetune',step,'loss',float(loss.detach()),'val',v,'selected',best_step,flush=True)
    for k,e in bundle.entries.items():e['net'].load_state_dict(state[k])
    save_bundle(a.output/'finetuned.pt',bundle,dict(dataset='nclt',seed=a.seed,updates=a.updates,selected_step=best_step,validation_rmse_m=best))
    dump(a.output/'finetune_log.json',history)
    return bundle


def figures(results,examples,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    colors={'Calibrated IMM':'#6B7280','Adaptive IMM':'#2A9D8F','Mismatched IMM':'#C84B31','IMM-KN v2 distill':'#C99742','IMM-KN v2':'#0F4C81'}
    nominal={m:r for (c,m),r in results.items() if c=='gps'}
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    names=list(nominal);axes[0].barh(names,[nominal[n]['mean_date_rmse_m'] or np.nan for n in names],color=[colors[n] for n in names]);axes[0].set_xlabel('Mean per-date position RMSE / m');axes[0].invert_yaxis()
    for m in ('Calibrated IMM','IMM-KN v2 distill','IMM-KN v2'):
        ex=examples[('gps',m)][0]
        if ex is not None: axes[1].plot(np.linalg.norm(ex['estimate'][:,:2]-ex['truth'][:,:2],axis=-1),color=colors[m],label=m,lw=1.2)
    axes[1].set_xlabel('Time / s');axes[1].set_ylabel('Position error / m');axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(ls='--',color='#E5E7EB',zorder=0);ax.set_axisbelow(True)
    fig.savefig(output/'nclt_quick_comparison.png',dpi=300,bbox_inches='tight');fig.savefig(output/'nclt_quick_comparison.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for i,ax in enumerate(axes):
        ex=examples[('gps','Calibrated IMM')][i]
        ax.plot(ex['truth'][:,0],ex['truth'][:,1],color='#374151',lw=1.2,label='Reference')
        for m in ('Calibrated IMM','IMM-KN v2'):
            e=examples[('gps',m)][i]
            if e is not None:ax.plot(e['estimate'][:,0],e['estimate'][:,1],color=colors[m],lw=.9,label=m)
        ax.set_title(examples[('gps','IMM-KN v2')][i]['date'] if 'date' in examples[('gps','IMM-KN v2')][i] else nominal['Calibrated IMM']['rows'][i]['date'])
        ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('X / m');ax.set_ylabel('Y / m')
    axes[0].legend(fontsize=7,frameon=False)
    fig.savefig(output/'nclt_trajectories.png',dpi=300,bbox_inches='tight');fig.savefig(output/'nclt_trajectories.pdf',bbox_inches='tight');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--distill-steps',type=int,default=100);p.add_argument('--updates',type=int,default=100);p.add_argument('--frames',type=int,default=32);p.add_argument('--burn-in',type=int,default=4);p.add_argument('--batch',type=int,default=4);p.add_argument('--teacher-frames',type=int,default=256);p.add_argument('--eval-every',type=int,default=25);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    if a.frames<=a.burn_in: p.error('frames must exceed burn-in')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(a.threads)
    spec,splits,source=load();validation=batches(splits['validation'],a.teacher_frames)
    dump(a.output/'protocol.json',dict(source=source,spec={k:np.asarray(getattr(spec,k)).tolist() for k in ('a','h','q','r','transition')},arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},scope='single-seed quick exploration, full test dates; not converged multi-seed publication comparison',device='CPU; existing v2 algebra',test_used_for_selection=False))
    bundle=distill(batches(splits['train'],a.teacher_frames,2),validation,spec,a)
    initial=load_bundle(a.output/'distill.pt');bundle=finetune(splits['train'],validation,spec,bundle,a)
    results={};examples={};bad=copy.copy(spec);bad.q=spec.q*.1;bad.r=spec.r*10;bad.transition=np.full((3,3),1/3)
    methods={'Calibrated IMM':(spec,None,False),'Adaptive IMM':(spec,None,True),'Mismatched IMM':(bad,None,False),'IMM-KN v2 distill':(spec,initial,False),'IMM-KN v2':(spec,bundle,False)}
    for condition,sensor,outage in [('gps','gps',0),('gps_outage20','gps',20),('rtk_sensitivity','rtk',0)]:
        records=splits['test'] if sensor=='gps' else load('rtk')[1]['test']
        records=[clip(r,outage=outage) for r in records]
        for name,(s,b,adaptive) in methods.items():
            if condition!='gps' and name=='IMM-KN v2 distill':continue
            result,ex=score(records,s,b,adaptive);results[(condition,name)]=result;examples[(condition,name)]=ex
            dump(a.output/condition/name.replace(' ','_')/'evaluation.json',result)
            for i,e in enumerate(ex):
                if e is not None:np.savez_compressed(a.output/condition/name.replace(' ','_')/f'example_{i}.npz',**e)
            print(condition,name,result['mean_date_rmse_m'],'failures',result['failed'],flush=True)
    dump(a.output/'summary.json',[dict(condition=c,method=m,**r) for (c,m),r in results.items()])
    figures(results,examples,a.output)
    lines=['# NCLT IMM-KN v2 quick validation','', 'Single seed 17 (or CLI seed), reduced exploratory budget; full three held-out test dates. Not a converged six-method comparison.','','| Condition | Method | Mean per-date RMSE / m | Failed dates |','|---|---|---:|---:|']
    for (c,m),r in results.items(): lines.append(f'| {c} | {m} | {r["mean_date_rmse_m"]} | {r["failed"]} |')
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n');(a.output/'COMPLETE').write_text('Training, held-out evaluation and figures finished.\n')
    print('COMPLETE',a.output,flush=True)

if __name__=='__main__': main()
