"""Frozen-weight held-out evaluation; explicit, never used to select weights.
Regenerated nominal, OOD or paired fixed-noise/missingness scenarios, not author data.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from data import generate,models
from model import GainExpert,Ensemble,analytic_imm
from run import scores,dump
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--count',type=int,default=1000);p.add_argument('--split',choices=['test','ood'],default='test')
    p.add_argument('--pd',type=float,default=1);p.add_argument('--range-std',type=float);p.add_argument('--angle-std-deg',type=float);p.add_argument('--device',default='cuda');a=p.parse_args()
    if not (a.run/'COMPLETE').exists():raise RuntimeError('Training not complete')
    if not 0<=a.pd<=1:raise ValueError('Invalid detection probability')
    torch.set_num_threads(1);pr=json.loads((a.run/'source.json').read_text());protocol=pr['protocol'];unit=protocol['unit_scale'];args=pr['arguments'];seed=args['seed'];literal=args['literal_ct']
    raw=generate(a.count,a.split,400 if a.split=='ood' else 200,seed,literal=literal);mask=np.ones(raw['mode'].shape,bool)
    for i,param in enumerate(raw['parameters']):
        g=np.random.default_rng(int(param[0])+9000001)
        if a.range_std is not None or a.angle_std_deg is not None:
            if a.range_std is None or a.angle_std_deg is None:raise ValueError('Supply both sensor standard deviations')
            x=raw['x'][i];rho=np.hypot(x[:,0],x[:,2])+g.normal(size=len(x))*a.range_std
            theta=np.arctan2(x[:,2],x[:,0])+g.normal(size=len(x))*np.deg2rad(a.angle_std_deg)
            raw['y'][i]=np.c_[rho*np.cos(theta),rho*np.sin(theta)]
        missing=np.random.default_rng(int(param[0])+9500001);mask[i]=missing.random(mask.shape[1])<a.pd;mask[i,0]=True
    A,H,G=models(literal);Q=G@G.T*protocol['nominal_sigma_q']**2/unit**2;R=np.eye(2)*protocol['nominal_sigma_r']**2/unit**2
    experts=[]
    for i,name in enumerate(['CV','CTmax','CTmin']):
        net=GainExpert(A[i],H,Q,R,hidden=protocol['expert_hidden'],fc1=protocol['expert_fc1'],fc2=protocol['expert_fc2']).to(a.device)
        net.load_state_dict(torch.load(a.run/name/'weights.pt',map_location=a.device,weights_only=True));net.eval();experts.append(net)
    outputs={m:[] for m in ['AvgKalmanNets','EnsKNets','AttEnsKNets']};probabilities={m:[] for m in ['EnsKNets','AttEnsKNets']};heads={}
    for kind,label in [('plain','EnsKNets'),('attention','AttEnsKNets')]:
        ck=torch.load(a.run/kind/'weights.pt',map_location=a.device,weights_only=False);net=Ensemble(kind,attention=ck['attention']).to(a.device);net.load_state_dict(ck['state']);net.eval();heads[label]=net
    with torch.inference_mode():
        for start in range(0,a.count,128):
            y=torch.tensor(raw['y'][start:start+128],device=a.device)/unit;valid=torch.tensor(mask[start:start+128],device=a.device)
            bank=[n.rollout(y,valid) for n in experts];ex=torch.stack([v[0] for v in bank],2);inn=torch.stack([v[1] for v in bank],2);s=torch.stack([v[2] for v in bank],2)
            # Missing raw input to the plain classifier uses current expert prediction;
            # this is a disclosed fallback, not an undocumented use of hidden truth.
            yf=torch.where(valid[...,None],y,ex.mean(2)[:,:,[0,2]])
            outputs['AvgKalmanNets'].append(ex.mean(2).cpu()*unit)
            for label,net in heads.items():
                est,d=net(ex,yf,inn,s);outputs[label].append(est.cpu()*unit);probabilities[label].append(d['probability'].cpu())
    rows=[];truth=torch.tensor(raw['x']);labels=torch.tensor(raw['mode'])
    with torch.inference_mode():
        AA=torch.tensor(A,dtype=torch.float64);HH=torch.tensor(H,dtype=torch.float64);QQ=torch.tensor(Q,dtype=torch.float64);RR=torch.tensor(R,dtype=torch.float64)
        pi=torch.tensor([[.95,.025,.025],[.05,.7,.25],[.05,.25,.7]],dtype=torch.float64)
        ie,ip=analytic_imm(torch.tensor(raw['y'],dtype=torch.float64)/unit,torch.tensor(mask),AA,HH,QQ,RR,pi)
        rows.append(dict(method='Nominal_IMM',**scores(ie*unit,truth,ip,labels)))
    for method,values in outputs.items():rows.append(dict(method=method,**scores(torch.cat(values),truth,torch.cat(probabilities[method]) if method in probabilities else None,labels)))
    name=f"{a.split}_n{a.count}_pd{a.pd}_r{a.range_std}_a{a.angle_std_deg}"
    out=a.run/'evaluation';out.mkdir(exist_ok=True);file=out/f'{name}.json'
    if file.exists():raise FileExistsError(file)
    dump(file,dict(scope='held-out regenerated evaluation; not the authors original test set',settings=vars(a)|{'run':str(a.run)},rows=rows,
        missing_initialization='first measurement retained; missing updates skip GRU/gain correction; classifier receives expert prediction'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
