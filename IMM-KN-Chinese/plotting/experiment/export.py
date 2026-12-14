from fit import *
import json,csv
D=Path(sys.argv[1])
out=D.parent
seeds=[17,29,41]
read=lambda path:json.loads(path.read_text())
def save(bank,rows,**arrays):
    with (D/(bank+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['method','seed','record','trial','rmse_x_m','rmse_y_m','rmse_position_m','switch_m','other_m']);w.writerows(rows)
    np.savez_compressed(D/(bank+'.npz'),**arrays)
def score(name,s,r,j,err,sw=None):
    a,b=np.sqrt((err**2).mean(0))
    rms=lambda e:np.sqrt((e**2).sum(1).mean())
    return [name,s,r,j,a,b,rms(err),*(('','') if sw is None else (rms(err[sw]),rms(err[~sw])))]
@torch.no_grad()
def sim(bank):
    prepare(bank)
    rep=3 if bank=='mujoco' else 1
    test=load(bank,BASE)[3]
    pairs=[(i,j) for i in range(len(test)) for j in range(rep)]
    Y=np.stack([observation(test[i],p.s,81000+100*i+j) for i,j in pairs])
    T=np.stack([test[i]['x'][:,[0,2]] for i,j in pairs])
    ex=dict(y=Y[0,2:],truth=T[0,2:],mode=test[0]['mode'][2:])
    rows=[]
    for key in ['IMM_calibrated','IMM_adaptive','IMM_mismatch','knet','split']:
        for s in (seeds if key in ['knet','split'] else [17]):
            src=out/'immkn_full_20261211/evaluation'/f'nominal__{bank}__{key}__seed{s}'
            a=np.load(src/'example.npz')
            np.testing.assert_allclose(Y[0],a['observations'])
            np.testing.assert_allclose(T[0],a['truth'][:,[0,2]])
            data=read(src/'evaluation.json')['rows']
            assert len(data)==len(pairs)
            x=a['estimate'][2:,[0,2]]
            np.testing.assert_allclose(score(key,s,0,0,x-ex['truth'])[6],data[0]['rmse_position_m'])
            if s==17:ex[key]=x
            for r,(i,j) in zip(data,pairs):
                assert str(test[i]['id'])==r['trajectory'] and j==r['trial'] and not r['failure']
                rows.append([key,s if key in ['knet','split'] else '',r['trajectory'],j,r['rmse_x_m'],r['rmse_y_m'],r['rmse_position_m'],'',''])
    for s in [0]+seeds:
        src=D/bank/str(s)
        net=V3.from_weights(src/f'fit_{s}.pt',p.s) if s else V3(p.s)
        X,U=net(tensor(Y))[:2]
        X=plane(X)[...,:2].numpy()
        key='ours' if s else 'init'
        if s in (0,17):ex[key]=X[0];ex[key+'_mu']=U[0].numpy()
        sub=[]
        for e,(i,j) in zip(X-T[:,2:],pairs):
            mode=test[i]['mode'];sw=np.convolve(np.r_[False,np.diff(mode)!=0],[1,1,1])[:len(mode)][2:]>0
            sub.append(score(key,s or '',test[i]['id'],j,e,sw if rep==1 else None))
        rows+=sub
        if s:np.testing.assert_allclose(np.mean([r[6] for r in sub[::rep]]),read(src/'after_fit.json')[str(s)]['mean']['rmse'])
    save(bank,rows,**ex)
if __name__=='__main__':sim(sys.argv[2])
