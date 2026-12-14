from common_scale import *
import sys,time
n,s=map(int,sys.argv[1:3])
folder=root/f'{n}_{s}_immkn'
folder.mkdir(exist_ok=True)
torch.manual_seed(s)
net=V3(spec)
opt=torch.optim.Adam(net.parameters(),lr=.001)
gen=torch.Generator().manual_seed(s+1000)
train=read('train',n)
val=read('validation')[:,:600]
@torch.no_grad()
def evaluate(z):
    net.eval()
    a=torch.cat([err(net(b[:,:,4:6])[0],b[:,2:,:4]) for b in z.split(200)])
    net.train()
    return a
best=anchor=float('inf')
logs=[]
started=time.monotonic()
seen=set()
for k in range(2401):
    if k%200==0:
        rmse=evaluate(val).mean().item()
        if rmse<best:
            best=rmse
            torch.save(net.state_dict(),folder/'best.pt')
            selected=k
        if rmse<anchor*.999:
            anchor,last=rmse,k
        logs.append(dict(step=k,val=rmse,selected=selected,seen=len(seen),elapsed=time.monotonic()-started))
        print(logs[-1],flush=True)
        dump(folder/'history.json',logs)
        if k==2400 or (k-last>=800 and len(seen)==n): break
    j=k%8
    if not j:
        # Cyclic random permutations give full trajectory coverage before early stopping.
        if k==0: indices=[]
        while len(indices)<64:indices.extend(torch.randperm(n,generator=gen).tolist())
        ids,indices=indices[:64],indices[64:]
        seen.update(ids)
        starts=torch.randint(2243,(64,1),generator=gen)
        b=train[torch.tensor(ids)[:,None],starts+torch.arange(258)]
        carry=None
        prior=[]
    i=j*32
    x,_,reg,carry=net(b[:,i+int(j>0):i+34,4:6],carry=carry)
    e=(x-b[:,i+2:i+34,:4])[:,:,[0,2]]
    if j==0:e=e[:,6:]
    means=e.mean(1)
    rolling=torch.stack(prior+[means]).mean(0)
    prior=(prior+[means.detach()])[-3:]
    loss=((e.square().sum(-1).mean(1)+1e-6)/300).sqrt().mean()+.35*((rolling.square().sum(-1)+1e-6)/300).sqrt().mean()+.01*reg
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if k%25==0: print(k+1,loss.item(),flush=True)
net.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
score(folder,evaluate(read('test')))
