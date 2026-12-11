"""Full validation trajectories only. No test-array access or test selection."""
import argparse,torch,numpy as np,time
from pathlib import Path
from common import CACHE,dump
from candidates.structured_imm.adapter import build_model,prepare


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();torch.set_num_threads(1);start=time.time()
    c=torch.load(CACHE,map_location='cpu',weights_only=False);spec=c['spec'];ck=torch.load(a.folder/'weights.pt',map_location='cpu',weights_only=False)
    net,unit=build_model(spec,ck['model_config']);net.load_state_dict({k:v.double() for k,v in ck['state'].items()});net.eval()
    y=torch.tensor(np.stack([r['y'] for r in c['validation']]),dtype=torch.float64);truth=torch.tensor(np.stack([r['x'] for r in c['validation']]),dtype=torch.float64)
    yn,_,offset=prepare(y,net.H,spec.position,unit)
    with torch.inference_mode():
        est,_,d=net.rollout(yn);est=est*unit+offset;cov=d['covariance']*unit**2
        error=est[:,2:]-truth[:,2:];pos=list(spec.position)
        nees=(error[...,None,:]@torch.linalg.solve(cov,error[...,None])).flatten()
        finite=bool(torch.isfinite(est).all() and torch.isfinite(cov).all())
        rows=[]
        for i in range(len(y)):
            rows.append(dict(trajectory=i,rmse_600_m=float(error[i,:598,pos].square().sum(-1).mean().sqrt()),
                rmse_2500_m=float(error[i,:,pos].square().sum(-1).mean().sqrt())))
    result=dict(scope='validation only; no test evaluation',selected_step=ck['selected_step'],finite=finite,
        mean_rmse_600_m=float(np.mean([r['rmse_600_m'] for r in rows])),mean_rmse_2500_m=float(np.mean([r['rmse_2500_m'] for r in rows])),
        mean_state_nees=float(nees.mean()),state_dimension=net.d,min_posterior_eigenvalue=float(torch.linalg.eigvalsh(cov).min()),
        seconds=time.time()-start,rows=rows)
    dump(a.folder/'full_validation.json',result)
    np.savez_compressed(a.folder/'validation_example.npz',truth=truth[0].numpy(),observations=y[0].numpy(),estimate=est[0].numpy(),probability=d['probability'][0].numpy(),
        Q=d['Q'][0].numpy()*unit**2,R=d['R'][0].numpy()*unit**2,transition=d['transition'][0].numpy(),covariance=cov[0].numpy())
    if not finite:raise FloatingPointError('Full validation failed')
    (a.folder/'VALIDATED').write_text('Full 8x2500 validation finite; inspect accuracy and calibration.\n');print(result,flush=True)


if __name__=='__main__':main()
