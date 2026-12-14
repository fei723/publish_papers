"""Run in the core_matrix training checkout with PYTHONPATH=. and arguments ARCHIVE DEST BANK SEED."""
from tasks.core_matrix.runner import load_task,training_records,build,prediction,minibatch,tensors,signature
from pathlib import Path
import torch,numpy as np,sys,json,hashlib
torch.set_num_threads(1)
archive,dest,bank,seed=sys.argv[1:]
seed=int(seed);dest=Path(dest);job=bank+str(seed)
src=Path(archive)/'training'/bank/'ensknets'/f'seed{seed}'
read=lambda p:json.loads(p.read_text())
proto=read(src/'protocol.json')
for name,h in proto['source_hashes'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
task=load_task(bank)
net=build(task,'ensknets',seed=seed).float()
ck=torch.load(src/'weights.pt',map_location='cpu',weights_only=True)
assert ck['task_signature']==signature(task)
net.load_state_dict(ck['state'])
best=min((v for v in read(src/'training.json')['history'] if v['step']>0 and v['validation_rmse_m'] is not None),key=lambda r:r['validation_rmse_m'])
summary=dict(bank=bank,seed=seed,stage_selected=ck['selected_step'],trained_step=best['step'],original_validation=best['validation_rmse_m'],params=sum(v.numel() for v in net.parameters()))
print(summary)
if ck['selected_step']==0:
    assert bank=='cvct' and not best['lr_reductions']
    state=torch.load(src/'expert1/last_training.pt',map_location='cpu',weights_only=False)
    rng=np.random.default_rng();rng.bit_generator.state=state['numpy_rng']
    net.cuda()
    net.experts.requires_grad_(False)
    data=training_records(task,'cuda')
    scale=torch.tensor(proto['loss_state_scales_normalized'],device='cuda')
    opt=torch.optim.AdamW([v for v in net.parameters() if v.requires_grad],lr=.0005,weight_decay=.01)
    torch.set_rng_state(state['torch_rng_cpu']);torch.cuda.set_rng_state_all(state['torch_rng_cuda'])
    net.train()
    for i in range(best['step']):
        b=minibatch(data,rng,64,16,task)
        x,aux=prediction(net,b)
        loss=(((x[:,8:]-b['x'][:,8:])/scale)**2).mean()
        prob=aux['probability'][:,8:].clamp_min(1e-12)
        loss=loss+.1*torch.nn.functional.nll_loss(prob.log().flatten(0,1),b['mode'][:,8:].flatten())/np.log(net.n)
        net.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),10,error_if_nonfinite=True);opt.step()
        if (i+1)%50==0: print(i+1,float(loss.detach()))
    summary['last_loss']=float(loss.detach())
    net.cpu()
else:assert ck['selected_step']==best['step']
net.eval()
torch.save(net.state_dict(),dest/(job+'.pt'))
with torch.inference_mode():
    for part in ['validation','test']:
        pairs=[(i,j) for i in range(len(task.splits[part])) for j in range(3 if bank=='mujoco' and part=='test' else 1)]
        rows=[tensors(task,task.splits[part][i],part,i,'cpu',trial=j) for i,j in pairs]
        y,valid,off=[torch.cat([r[k] for r in rows]) for k in ['y','valid','offset']]
        assert valid.all()
        est=(net(y,valid)[0]*task.unit+off).numpy()[:,2:,[0,2]]
        target=np.stack([task.splits[part][i]['x'][2:,[0,2]] for i,j in pairs])
        err=est-target
        summary[part]=float(np.sqrt((err**2).sum(2).mean(1)).mean())
        print(part,summary[part],flush=True)
        if part=='test':
            np.savez_compressed(dest/(job+'.npz'),x=est,t=target,y=np.stack([r['observation']['y'] for r in rows]))
(dest/(job+'.json')).write_text(json.dumps(summary,indent=2))
