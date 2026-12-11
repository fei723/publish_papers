"""Validation-only interventions on frozen IMM-KN heads; never trains or reads test.

Analytic bypasses reconstruct P from the provided mixed covariance, and S from
H P H' + nominal R. Thus Q/P/S can be enabled independently without editing the
frozen filter. Additional safeguards are diagnostic interventions, not a final model.
"""
import argparse, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import torch
from common import SUITE, dump
from revision.consistent_imm import filter_imm, spd
from revision.train_causal import Predictor, windows


def stats(v):
    x=np.asarray(v,float).ravel()
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(np.max(x))) if x.size else {}


class Intervention:
    def __init__(self,bundle,spec,enabled,guard=None):
        self.net=Predictor(bundle);self.spec=spec;self.enabled=enabled;self.guard=guard
        self.include_covariance_context=True;self.samples={};self.trace=[];self.t=0
    def reset(self):self.net.reset();self.samples={};self.trace=[];self.t=0
    def __call__(self,key,feature):
        s=self.spec;d=s.h.shape[1];f=np.asarray(feature)
        if key=='mu':return s.transition.ravel()
        if key=='Q':analytic=s.q;self.t+=1
        elif key.startswith('P'):
            j=int(key[1:]);p0=f[-d*d:].reshape(d,d);q=f[d:d+d*d].reshape(d,d)
            analytic=s.a[j]@p0@s.a[j].T+q
        else:
            pp=f[:d*d].reshape(d,d);analytic=s.h@pp@s.h.T+s.r
        if key[0] not in self.enabled:return analytic.ravel()
        out=self.net(key,f);e=self.net.entries[key][1];z=(f-e['mean'])/e['std']
        sm=self.samples.setdefault(key,dict(z=[],negative=[],relative=[],r_negative=[],r_ratio=[],gain=[],r_floor=[],trace_ratio=[]))
        sm['z'].append(z)
        dim=d if key[0] in ('Q','P') else len(s.r)
        mat=out.reshape(dim,dim);symmetric=(mat+mat.T)*.5
        sm['negative'].append(float(np.linalg.eigvalsh(symmetric).min()<1e-8))
        sm['relative'].append(float(np.linalg.norm(symmetric-analytic)/max(np.linalg.norm(analytic),1e-10)))
        if key.startswith('S'):
            residual=symmetric-s.h@pp@s.h.T;ev=np.linalg.eigvalsh(residual)
            r=spd(residual);ss=spd(s.h@pp@s.h.T+r);gain=np.linalg.solve(ss,s.h@pp).T
            sm['r_negative'].append(float(ev.min()<1e-8));sm['r_floor'].append(float(np.mean(ev<1e-8)))
            sm['r_ratio'].append(float(np.trace(r)/np.trace(s.r)))
            sm['gain'].append(float(np.trace(s.h@gain)/len(s.r)))
            if self.guard=='r_floor':
                # Whiten by nominal R, then floor dimensionless R eigenvalues at .25.
                w,v=np.linalg.eigh(s.r);rt=(v*np.sqrt(w))@v.T;irt=(v*(1/np.sqrt(w)))@v.T
                w,v=np.linalg.eigh(irt@residual@irt)
                r=rt@((v*np.maximum(w,.25))@v.T)@rt
                out=(s.h@pp@s.h.T+r).ravel()
            if self.t%10==0:self.trace.append(dict(step=self.t+1,branch=int(key[1:]),r_ratio=sm['r_ratio'][-1],gain=sm['gain'][-1],r_negative=sm['r_negative'][-1]))
        return out
    def audit(self):
        result={}
        for key,s in self.samples.items():
            z=np.abs(np.asarray(s['z']));entry=self.net.entries[key][1]
            result[key]=dict(feature_abs_z=stats(z),feature_fraction_gt5=float(np.mean(z>5)),
                feature_fraction_gt10=float(np.mean(z>10)),near_constant_training_features=int(np.sum(entry['std']<=1.01e-6)),
                per_feature_abs_z_p95=np.quantile(z,.95,axis=0).tolist(),
                non_spd_fraction=float(np.mean(s['negative'])),relative_to_analytic=stats(s['relative']),
                r_non_spd_fraction=float(np.mean(s['r_negative'])) if s['r_negative'] else None,
                r_trace_to_nominal=stats(s['r_ratio']),r_eigen_floor_fraction=stats(s['r_floor']),
                measurement_gain=stats(s['gain']))
        return result


def teacher_audit(bundle,cache,frames):
    predictor=Predictor(bundle);rows={}
    for key,(net,e) in predictor.entries.items():
        errors=[];labels=[];preds=[];neg=[];zall=[];rneg=[]
        with torch.inference_mode():
            for r in cache['validation']:
                f=r['features'][key][:frames-2];target=r['labels'][key][:frames-2]
                z=(f-e['mean'])/e['std'];wx=windows(z,e['window'])
                out=np.concatenate([net(torch.tensor(wx[j:j+256],dtype=torch.float32)).numpy() for j in range(0,len(wx),256)])*e['scale']
                errors.append((out-target)/e['scale']);labels.append(target);preds.append(out);zall.append(z)
                if key!='mu':
                    dim=int(np.sqrt(out.shape[-1]));mat=out.reshape(-1,dim,dim);mat=(mat+mat.transpose(0,2,1))*.5
                    neg.extend((np.linalg.eigvalsh(mat).min(axis=1)<1e-8).tolist())
                    if key.startswith('S'):
                        d=cache['spec'].h.shape[1];pp=f[:,:d*d].reshape(-1,d,d);h=cache['spec'].h
                        residual=mat-h@pp@h.T;rneg.extend((np.linalg.eigvalsh(residual).min(axis=1)<1e-8).tolist())
        row=dict(normalized_mse=float(np.mean(np.concatenate(errors)**2)),feature_abs_z=stats(np.abs(np.concatenate(zall))),
                 non_spd_fraction=float(np.mean(neg)) if neg else None,r_non_spd_fraction=float(np.mean(rneg)) if rneg else None)
        if key.startswith('P'):
            y=np.concatenate(labels).reshape(-1,4,4);p=np.concatenate(preds).reshape(-1,4,4)
            for block,ii,jj in [('position',[0,2],[0,2]),('velocity',[1,3],[1,3]),('cross',[0,2],[1,3])]:
                a=p[:,ii][:,:,jj];b=y[:,ii][:,:,jj]
                row[block+'_relative_frobenius']=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
        rows[key]=row
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,29,41]);p.add_argument('--frames',type=int,default=600)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('reports')/'covariance_diagnosis_20261211');a=p.parse_args()
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False)
    source=SUITE/'runs/exp1_cvct_development_20261211';cachepath=source/'training_cache.pt'
    cache=torch.load(cachepath,map_location='cpu',weights_only=False);spec=cache['spec'];pos=list(spec.position);rows=[];start=time.time();audits={}
    masks=['','Q','P','S','QP','QS','PS','QPS']
    provenance=dict(cache_sha256=hashlib.sha256(cachepath.read_bytes()).hexdigest(),weights={})
    for seed in a.seeds:
        path=source/f'original_window10_seed{seed}/weights.pt';bundle=torch.load(path,map_location='cpu',weights_only=False)
        provenance['weights'][str(seed)]=hashlib.sha256(path.read_bytes()).hexdigest()
        audits[str(seed)]=teacher_audit(bundle,cache,a.frames);dump(a.output/'teacher_input_audit.json',audits)
        for mask,guard in [(m,None) for m in masks]+[('QPS','r_floor')]:
            values=[];details=[]
            for i,r in enumerate(cache['validation']):
                predictor=Intervention(bundle,spec,mask,guard)
                estimate,_,_,diagnostic=filter_imm(r['y'][:a.frames],spec,predictor,learn_cov=True)
                rmse=float(np.sqrt(np.mean(np.sum((estimate[2:,pos]-r['x'][2:len(estimate),pos])**2,axis=1))))
                values.append(rmse);details.append(dict(trajectory=i,rmse_m=rmse,filter=diagnostic,audit=predictor.audit()))
                if seed==17 and i==0 and mask in ('QPS','S'):
                    dump(a.output/f'trace_seed17_{mask}_{guard or "plain"}.json',predictor.trace)
            row=dict(seed=seed,heads=mask or 'analytic',guard=guard,rmse_m=float(np.mean(values)),trajectories=values)
            rows.append(row);dump(a.output/f'detail_seed{seed}_{mask or "analytic"}_{guard or "plain"}.json',details)
            dump(a.output/'summary.json',dict(scope='validation only, no training or test evaluation',frames=a.frames,seeds=a.seeds,rows=rows,seconds=time.time()-start,provenance=provenance))
            print(row,flush=True)
    (a.output/'COMPLETE').write_text('Validation interventions completed; no test data used.\n')


if __name__=='__main__':main()
