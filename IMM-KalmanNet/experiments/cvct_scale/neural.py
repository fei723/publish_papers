"""CV/CT only. One pair of frozen experts per size/seed for both fusion methods."""
from common_scale import *
import sys,time,math
from torch import nn
from tasks.core_matrix.models import GainExpert
n,seed=int(sys.argv[1]),int(sys.argv[2])
method=sys.argv[3]
smoke='--check' in sys.argv
prefix=('check_' if smoke else '')+f'{n}_{seed}_'
train=read('train',n).float().cuda()
val=read('validation')[:8 if smoke else 200,:64 if smoke else 600].float().cuda()
scale=train[:,:,:4].std((0,1)).div(task.unit).clamp_min(1)
scale[[0,2]]=1.
def unpack(z):
    return normalize(task,z[:,:,4:6],z[:,:,:4])[:2]
def predict(model,z):
    y,_=unpack(z)
    return model(y,torch.ones(y.shape[:2],device=y.device,dtype=torch.bool))[0]
def error(z,x):
    return err(x[:,2:].double(),unpack(z)[1][:,2:].double())*task.unit

class Head(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.attention=attention
        self.corr=reference.FusionBranch(4 if attention else 8,8)
        self.prob=reference.FusionBranch(4 if attention else 2,2)
        for h in [self.corr,self.prob]:
            nn.init.zeros_(h.output.bias)
            nn.init.zeros_(h.output.weight)
    def forward(self,features):
        bank=features[:,:,:8].unflatten(-1,(2,4))
        if self.attention:
            c=p=features[:,:,10:]
        else:
            c,p=features[:,:,:8],features[:,:,8:10]
        delta=self.corr(c)[0].reshape_as(bank)
        logits=self.prob(p)[0]
        return ((bank+delta)*logits.softmax(-1).unsqueeze(-1)).sum(2),logits

@torch.no_grad()
def features(experts,z):
    y,_=unpack(z)
    xs=[];vs=[];ss=[]
    for model in experts:
        # Both experts initialize from observation 1. Frame 0 is only a prefix.
        x,v,S=model.rollout(y[:,1:])
        xs.append(torch.cat([y[:,:1]@model.H,x],1))
        vs.append(torch.cat([v[:,:1],v],1))
        ss.append(torch.cat([S[:,:1],S],1))
    X=torch.stack(xs,2)
    a,nis=reference.innovation_attention(torch.stack(vs,2),torch.stack(ss,2),'paper_positive_nis')
    out=torch.cat((X.flatten(2),y,(X*a.unsqueeze(-1)).sum(2)),2)
    if not torch.isfinite(out).all():raise FloatingPointError('expert feature divergence')
    return out

def fit(net,name,cache=None):
    dest=root/(prefix+name)
    dest.mkdir(exist_ok=True)
    path=dest/'weights.pt'
    if not smoke and (dest/'done.json').exists():
        net.load_state_dict(torch.load(path,weights_only=True))
        return net.eval()
    gen=torch.Generator().manual_seed(seed)
    fusion=cache is not None
    if name=='split':
        opts=[torch.optim.Adam(g,lr=.0001) for g in net.net.groups()]
    else:
        opts=[torch.optim.AdamW(net.parameters(),lr=.0005 if fusion else .0001)]
    best=anchor=float('inf')
    last=0;selected=None
    logs=[];indices=[];seen=set()
    start=time.monotonic()
    cap,every=(2,1) if smoke else (4000,250)
    for k in range(cap+1):
        if k%every==0:
            net.eval()
            with torch.no_grad():
                est=net(cache[1])[0] if fusion else predict(net,val)
                v=error(val,est).mean().item()
            if math.isfinite(v) and v<best:
                best=v;selected=k
                torch.save(net.state_dict(),path)
            if math.isfinite(v) and v<anchor*.999:
                anchor=v;last=k
            logs.append(dict(step=k,val=v if math.isfinite(v) else None,selected=selected,seen=len(seen),seconds=time.monotonic()-start))
            print(name,logs[-1],flush=True)
            dump(dest/'history.json',logs)
            if k==cap or (k-last>=1500 and len(seen)==n and selected is not None): break
            if k-last in [500,1000]:
                for opt in opts:
                    for group in opt.param_groups: group['lr']*=.5
            net.train()
        size=64
        while len(indices)<size:indices.extend(torch.randperm(n,generator=gen).tolist())
        ids,indices=indices[:size],indices[size:]
        seen.update(ids)
        i=torch.tensor(ids,device='cuda')[:,None]
        j=(torch.randint(2437,(size,1),generator=gen)+torch.arange(64)).cuda()
        z=train[i,j]
        if fusion:
            x,logits=net(cache[0][i,j])
            target=cache[2][i,j]
        else:
            x=predict(net,z)
            target=unpack(z)[1]
        loss=((x[:,8:]-target[:,8:])/scale).square().mean()
        if fusion:
            loss=loss+.1*nn.functional.cross_entropy(logits[:,8:].flatten(0,1),z[:,8:,6].long().flatten())/math.log(2)
        net.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
        for opt in opts:opt.step()
        if k%50==0:print(name,k+1,loss.item(),flush=True)
    if selected is None:raise FloatingPointError('no finite validation')
    net.load_state_dict(torch.load(path,weights_only=True))
    dump(dest/'done.json',logs[-1])
    return net.eval()

torch.manual_seed(seed)
if method in ('split','knet'):
    model=fit(build(task,method,index=0).float().cuda(),method)
    if not smoke:
        with torch.no_grad():
            scores=[]
            for z in read('test').split(200):
                z=z.float().cuda()
                scores.append(error(z,predict(model,z)))
            score(root/(prefix+method),torch.cat(scores))
elif method=='pair':
    experts=[]
    for idx in range(2):
        torch.manual_seed(seed+idx)
        e=fit(GainExpert(task,idx).cuda(),f'expert{idx}')
        m=reference.GainExpert(e.A.cpu(),e.H.cpu(),e.Q.cpu(),e.R.cpu()).cuda()
        m.load_state_dict(dict(e.state_dict(),eye=m.eye))
        experts.append(m.eval())
        with torch.no_grad():
            z=val[:4,:64]
            torch.testing.assert_close(m.rollout(unpack(z)[0][:,1:])[0],predict(e,z)[:,1:],atol=2e-4,rtol=2e-4)
    print('building causal expert cache',flush=True)
    cache=(torch.cat([features(experts,z) for z in train.split(256)]),features(experts,val),unpack(train)[1])
    heads={}
    for name in ['ensknets','attensknets']:
        torch.manual_seed(seed)
        heads[name]=fit(Head(name=='attensknets').cuda(),name,cache)
    if not smoke:
        results={name:[] for name in heads}
        with torch.no_grad():
            for z in read('test').split(200):
                z=z.float().cuda()
                f=features(experts,z)
                for name,head in heads.items():
                    results[name].append(error(z,head(f)[0]))
        for name in heads:score(root/(prefix+name),torch.cat(results[name]))
else:raise ValueError(method)
