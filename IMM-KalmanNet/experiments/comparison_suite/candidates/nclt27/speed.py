from candidates.imm_ekf.train import *
import statistics
cfg=dict(q=.035,gyro=.12,yaw=.35)
def bench(src,b,device):
    torch.manual_seed(17)
    net=Policy('full').to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    base=tuple(v.to(device) for v in constants(np.load(src/'fit.npz')['R'],cfg))
    m,g,t,h=data(src,'train')
    j=np.flatnonzero(np.isfinite(g[:-16]).all(1))[:b]
    M=m[j[:,None]*5+np.arange(81)]
    Y=g[j[:,None]+np.arange(17)]
    X=torch.stack([history(x,y) for x,y in zip(M,Y)]).to(device)
    M,Y,T=[tensor(v).to(device) for v in (M,Y,t[j[:,None]+np.arange(4,17)])]
    times=[]
    for i in range(7):
        start=time.perf_counter()
        est,_,kl,f=forward(M,Y,X,net,base)
        loss=(est[:,3:,:2]-T).square().sum(-1).mean()/base[4].trace()+.25*kl+.002*f.log().square().mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if device=='cuda':torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        if not i:check=torch.cat([est.flatten(),*[p.grad.flatten() for p in net.parameters()]]).detach().cpu()
    print(b,device,statistics.median(times[2:]),flush=True)
    return check
if __name__=='__main__':
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(),flush=True)
    for b in (8,22,132):
        a,b2=[bench(Path(sys.argv[1]),b,d) for d in ('cpu','cuda')]
        print('max delta',float((a-b2).abs().max()),flush=True)
        torch.testing.assert_close(a,b2,atol=1e-8,rtol=1e-8)
