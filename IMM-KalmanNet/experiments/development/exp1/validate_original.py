"""Downstream validation diagnostic for reproduced original heads; never reads test."""
import time,torch,numpy as np
from common import RUN,dump
from revision.consistent_imm import filter_imm
from revision.train_causal import Predictor


def main():
    torch.set_num_threads(1);source=RUN.parent/'exp1_cvct_development_20261211';cache=torch.load(source/'training_cache.pt',map_location='cpu',weights_only=False);spec=cache['spec'];pos=list(spec.position);rows=[];started=time.time()
    for seed in [17,29,41]:
        bundles={window:torch.load(source/f'original_window{window}_seed{seed}/weights.pt',map_location='cpu',weights_only=False) for window in [10,1]}
        for method in ['Calibrated_IMM','Adaptive_IMM','Mixing_only','Cov_only','Full_window10','Full_frame1']:
            predictor=Predictor(bundles[1 if method=='Full_frame1' else 10]) if method not in ['Calibrated_IMM','Adaptive_IMM'] else None
            values=[];failures=[]
            for i,r in enumerate(cache['validation']):
                y=r['y'][:600]
                try:
                    est,_,_,diagnostic=filter_imm(y,spec,predictor,learn_mix=method in ['Mixing_only','Full_window10','Full_frame1'],learn_cov=method in ['Cov_only','Full_window10','Full_frame1'],adaptive=method=='Adaptive_IMM')
                    value=float(np.sqrt(np.mean(np.sum((est[2:,pos]-r['x'][2:len(est),pos])**2,axis=1))))
                    if not np.isfinite(value):raise FloatingPointError('nonfinite output')
                    values.append(value)
                except (FloatingPointError,ValueError,np.linalg.LinAlgError,RuntimeError) as e:failures.append(dict(trajectory=i,error=str(e)))
            row=dict(seed=seed,method=method,validation_rmse_m=float(np.mean(values)) if values and not failures else None,failures=failures,validation_trajectories=len(cache['validation']));rows.append(row);print(row,flush=True)
            dump(source/'validation_original.json',dict(stage='development validation only; not a paper ranking',rows=rows,seconds=time.time()-started,test_evaluated=False))
    (source/'VALIDATION_COMPLETE').write_text('Original-route validation diagnostics complete; inspect failures.\n')
if __name__=='__main__':main()
