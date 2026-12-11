"""Verify finished Split fixes on all validation frames, without opening test data."""
import time,json,hashlib,torch,numpy as np
from common import RUN,dump
from adapters.official import SplitKalmanNet
from train_official import prepare


def main():
    torch.set_num_threads(1);cache=torch.load(RUN/'training_cache.pt',map_location='cpu',weights_only=False);spec=cache['spec'];pos=list(spec.position);rows=[];started=time.time()
    for seed in [17,29,41]:
        folder=RUN/f'split_seed{seed}'
        while not (folder/'COMPLETE').exists():
            if (folder/'FAILURE.json').exists():break
            if time.time()-started>3600:raise TimeoutError('Training not finished within validation monitor budget')
            time.sleep(5)
        if not (folder/'COMPLETE').exists():
            rows.append(dict(seed=seed,status='training_failed',details=json.loads((folder/'FAILURE.json').read_text())))
        else:
            checkpoint=folder/'weights.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False);torch.manual_seed(seed);net=SplitKalmanNet(ck['A'],ck['H'])
            initial=net.kernel.l2[-1].weight.detach().clone();net.load_state_dict(ck['state']);net.eval();change=(net.kernel.l2[-1].weight.detach()-initial).reshape(4,4,-1).abs().amax(dim=(1,2)).tolist();metrics=[]
            with torch.no_grad():
                for index,record in enumerate(cache['validation']):
                    y=record['y'][None];yn,_,offset=prepare(y,None,spec.h,pos,ck['state_scale'],ck['observation_scale']);est=net.rollout(torch.tensor(yn,dtype=torch.float32)).numpy()[0]*ck['state_scale']+offset[0]
                    finite=bool(np.isfinite(est).all());result=dict(trajectory=index,frames=len(est),finite=finite)
                    for length in [600,len(est)]:
                        e=est[2:length,pos]-record['x'][2:length,pos];value=float(np.sqrt(np.mean(np.sum(e*e,axis=1)))) if finite else None;result[f'rmse_{length}_m']=value
                    metrics.append(result)
            complete=all(m['finite'] for m in metrics);total=len(cache['validation'][0]['x'])
            rows.append(dict(seed=seed,status='validation_finite' if complete else 'validation_failed',selected_step=ck['selected_step'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),P_output_row_weight_change=change,velocity_output_rows_updated=change[1]>0 and change[3]>0,mean_rmse_first600_m=float(np.mean([m['rmse_600_m'] for m in metrics])) if complete else None,mean_rmse_full_m=float(np.mean([m[f'rmse_{total}_m'] for m in metrics])) if complete else None,trajectories=metrics))
        dump(RUN/'full_validation_verification.json',dict(scope='validation only, not paper ranking',test_evaluated=False,execution='CPU FP32, scalar independent trajectory, full2500frames',rows=rows));print(rows[-1],flush=True)
    (RUN/'FULL_VALIDATION_COMPLETE').write_text('Inspect all validation rows and gradient changes; test was not evaluated.\n')
if __name__=='__main__':main()
