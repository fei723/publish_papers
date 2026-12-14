from export import *
b=sys.argv[2];prepare(b)
test=load(b,BASE)[3]
pairs=[(i,j) for i in range(len(test)) for j in range(3 if b=='mujoco' else 1)]
Y=tensor(np.stack([observation(test[i],p.s,81000+100*i+j) for i,j in pairs]))
T=tensor(np.stack([test[i]['x'][2:,[0,2]] for i,j in pairs]))
def evaluate(pair):
    s,head=pair
    net=V3.from_weights(D/b/str(s)/f'fit_{s}.pt',p.s)
    with torch.no_grad():
        if head=='R':net.rhead.weight.zero_();net.rhead.bias.zero_()
        else:
            idx=slice(0,1) if head=='Q' else slice(1,None)
            net.head.weight[idx].zero_();net.head.bias[idx].zero_()
        v=(plane(net(Y)[0])[...,:2]-T).square().sum(-1).mean(1).sqrt().numpy()
    return [[s,head,i,j,r] for (i,j),r in zip(pairs,v)]
with mp.get_context('fork').Pool(5) as pool, (D/(b+'_heads.csv')).open('w') as f:
    w=csv.writer(f);w.writerow(['seed','disabled','index','trial','rmse_m'])
    for rows in pool.map(evaluate,[(s,h) for s in seeds for h in ['R','Q','Pi']]):w.writerows(rows)
