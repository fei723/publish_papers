"""Trajectory-clustered summary, shared by result plotting. No inference dependencies."""
import numpy as np

def aggregate(rows):
    result={}
    for name in sorted(set(r['method'] for r in rows)):
        group=[r for r in rows if r['method']==name];ok=[r for r in group if not r['failed']]
        # Average replicates within trajectory before bootstrapping independent trajectories.
        ids=sorted(set(r['trajectory'] for r in ok));values=np.array([np.mean([r['rmse_position_m'] for r in ok if r['trajectory']==i]) for i in ids])
        ci=np.percentile(np.random.default_rng(0).choice(values,(2000,len(values)),replace=True).mean(1),[2.5,97.5]).tolist() if len(values) else None
        result[name]=dict(runs=len(group),failed=len(group)-len(ok),independent_trajectories=len(ids),mean_rmse_position_m=float(values.mean()) if len(values) else None,trajectory_bootstrap_ci95_m=ci)
        for key in ['rmse_x_m','rmse_y_m','mode_accuracy','balanced_mode_accuracy','coverage95','milliseconds_per_step','mode_brier','switch_miss_fraction']:
            entries=[r[key] for r in ok if key in r]
            if entries:result[name]['mean_'+key]=float(np.mean(entries))
    return result

