"""Frozen-head gain audit under teacher inputs; validation labels are diagnostic only."""
import torch,numpy as np
from pathlib import Path
from common import SUITE,dump
from revision.train_causal import Predictor,windows
from revision.consistent_imm import spd


def main():
    torch.set_num_threads(1);source=SUITE/'runs/exp1_cvct_development_20261211'
    cache=torch.load(source/'training_cache.pt',map_location='cpu',weights_only=False);s=cache['spec'];h=s.h;rows=[]
    for seed in [17,29,41]:
        bundle=torch.load(source/f'original_window10_seed{seed}/weights.pt',map_location='cpu',weights_only=False);predictor=Predictor(bundle)
        for j in [0,1]:
            key=f'P{j}';net,e=predictor.entries[key];kg=[];effects=[];e0=[];e1=[];asym=[];ppblock=[]
            with torch.inference_mode():
                for rec in cache['validation']:
                    f=rec['features'][key][:598];target=rec['labels'][key][:598].reshape(-1,4,4)
                    wx=windows((f-e['mean'])/e['std'],e['window'])
                    out=np.concatenate([net(torch.tensor(wx[k:k+256],dtype=torch.float32)).numpy() for k in range(0,len(wx),256)])*e['scale'];out=out.reshape(-1,4,4)
                    for t,(raw,ptrue) in enumerate(zip(out,target)):
                        r=spd(rec['labels'][f'S{j}'][t].reshape(2,2)-h@ptrue@h.T)
                        pp=spd(raw);k=np.linalg.solve(h@pp@h.T+r,h@pp).T;kt=np.linalg.solve(h@ptrue@h.T+r,h@ptrue).T
                        kg.append(np.linalg.norm(k-kt)**2);e0.append(np.linalg.norm(kt)**2)
                        v=rec['features'][f'S{j}'][t,16:18];effects.append((k-kt)@v)
                        asym.append(np.linalg.norm(raw-raw.T)/max(np.linalg.norm(raw),1e-12))
            effects=np.asarray(effects)
            rows.append(dict(seed=seed,branch=j,relative_gain_frobenius=float(np.sqrt(np.sum(kg)/np.sum(e0))),
                instantaneous_position_update_difference_rms=float(np.sqrt(np.mean(np.sum(effects[:,[0,2]]**2,axis=1)))),
                instantaneous_velocity_update_difference_rms=float(np.sqrt(np.mean(np.sum(effects[:,[1,3]]**2,axis=1)))),
                raw_asymmetry_relative_mean=float(np.mean(asym))))
    out=Path(__file__).with_name('reports')/'covariance_diagnosis_20261211/gain_teacher_audit.json'
    dump(out,dict(scope='teacher-input diagnostic only; not online inference or a new baseline',rows=rows));print(rows,flush=True)


if __name__=='__main__':main()
