"""Independent full trajectories, observed initialization, and train-only calibration."""
import hashlib,json
from pathlib import Path
import numpy as np
from .model import propagate

SPLIT_CODES = {'train':11,'validation':23,'test':37}


def generate_split(config, split, count=None):
    if config['observation'] != 'identity_3d':raise ValueError('Only full 3D observations implemented')
    count = config['counts'][split] if count is None else count
    T = config['steps']
    if count < 1 or T <= config['skip_initial_samples'] or config['burn_steps'] < 0:
        raise ValueError('Positive trajectory count, valid burn-in and enough evaluation samples required')
    if min(config['process_variance'],config['observation_variance'],config['initial_std']) < 0:
        raise ValueError('Noise variances and initial standard deviation must be nonnegative')
    x = np.zeros((count,T,3)); y = x.copy()
    states=[];process_noise=[];observation_noise=[]
    for i in range(count):
        streams = np.random.SeedSequence([config['seed'],SPLIT_CODES[split],i]).spawn(3)
        init,process,observation = [np.random.default_rng(s) for s in streams]
        states.append(np.array(config['initial_mean'])+init.normal(0,config['initial_std'],3))
        process_noise.append(process.normal(0,np.sqrt(config['process_variance']),(T-1,3)))
        observation_noise.append(observation.normal(0,np.sqrt(config['observation_variance']),(T,3)))
    state=np.stack(states);process_noise=np.stack(process_noise)
    for _ in range(config['burn_steps']):
        state=propagate(state,config['parameters'],config['dt'],config['truth_substeps'])
    x[:,0]=state
    for t in range(1,T):
        state=propagate(state,config['parameters'],config['dt'],config['truth_substeps'])+process_noise[:,t-1]
        x[:,t]=state
    y=x+np.stack(observation_noise)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise FloatingPointError('Invalid simulation')
    return dict(truth=x,observations=y)


def positive(a):
    a=(a+np.swapaxes(a,-1,-2))/2;w,v=np.linalg.eigh(a)
    return (v*np.maximum(w,1e-10)[...,None,:])@np.swapaxes(v,-1,-2)


def calibrate(config, train):
    x,y=train['truth'],train['observations']
    pred=propagate(x[:,:-1],config['parameters'],config['dt'],config['filter_substeps'])
    e=(x[:,1:]-pred).reshape(-1,3);v=(y-x).reshape(-1,3)
    # Residual second moments include nominal discretization bias, rather than
    # silently using known simulator Q/R as a fitted traditional baseline.
    return dict(q=positive(e.T@e/len(e)).tolist(),r=positive(v.T@v/len(v)).tolist(),
                source='train only; uncentred residual second moments; no validation/test fitting')


def save_dataset(config, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);seen=set();parts={}
    for name in SPLIT_CODES:
        records=generate_split(config,name);parts[name]=records
        for x in records['truth']:
            h=hashlib.sha256(x.tobytes()).hexdigest()
            if h in seen:raise ValueError('Duplicate full trajectory across splits')
            seen.add(h)
        np.savez_compressed(output/f'{name}.npz',**records)
    (output/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
    (output/'calibration.json').write_text(json.dumps(calibrate(config,parts['train']),indent=2)+'\n')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


def load_dataset(path):
    path=Path(path)
    for name,digest in json.loads((path/'SHA256.json').read_text()).items():
        if Path(name).name!=name or hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Dataset checksum mismatch: '+name)
    config=json.loads((path/'protocol.json').read_text());cal=json.loads((path/'calibration.json').read_text())
    records={}
    for name in SPLIT_CODES:
        with np.load(path/f'{name}.npz') as f:records[name]={k:f[k] for k in ['truth','observations']}
    return config,cal,records
