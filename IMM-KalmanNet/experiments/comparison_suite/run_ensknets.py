"""Unified plain EnsKNets baseline. Validation is explicit; test is never automatic."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from common import ROOT, BASE, load, observation, trajectory_metrics
from baselines.ensknets import Fusion, Predictor, reference, expert_rollout
from candidates.structured_imm.adapter import prepare


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def training_data(kind, spec, records, noise_seed, device, unit, modes=False):
    H = torch.tensor(spec.h, dtype=torch.float32, device=device)
    result = []
    for i, rec in enumerate(records):
        y = torch.tensor(observation(rec, spec, noise_seed+i), dtype=torch.float32, device=device)[None]
        x = torch.tensor(rec['x'], dtype=torch.float32, device=device)[None]
        yn, xn, _ = prepare(y, H, spec.position, unit, x=x)
        row = dict(y=yn[0], x=xn[0])
        if modes:
            from cvct_core import gen_switching_traj
            truth, _, labels, *_ = gen_switching_traj(list(spec.a), [spec.h]*len(spec.a), len(rec['x']), np.random.default_rng(40000+i))
            np.testing.assert_allclose(truth.T, rec['x'], atol=1e-10, rtol=1e-10)
            row['mode'] = torch.tensor(labels, dtype=torch.long, device=device)
        result.append(row)
    return result


def sample(data, rng, length, batch, cached=None):
    rows = []
    for i in rng.integers(0, len(data), batch):
        rec = data[i]
        begin = int(rng.integers(0, len(rec['y'])-length+1))
        row = {k:v[begin:begin+length] for k,v in rec.items()}
        if cached is not None:
            row['experts'] = cached[i][begin:begin+length]
        rows.append(row)
    return {k:torch.stack([r[k] for r in rows]) for k in rows[0]}


def train(a):
    spec, tr, va, _, _ = load(a.dataset, BASE)
    if spec.h.shape != (2,4):
        raise ValueError('This adaptation supports 4D planar state and 2D position observations only')
    out = a.output_root / f'{a.dataset}_ensknets_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    unit = float(np.sqrt(np.exp(np.log(np.diag(spec.r)).mean())))
    tr = training_data(a.dataset, spec, tr, 21000, a.device, unit, modes=a.dataset=='cvct')
    va = training_data(a.dataset, spec, va, 31000, a.device, unit)
    protocol = dict(dataset=a.dataset, seed=a.seed, expert_updates=a.steps, fusion_updates=a.steps,
        mode_supervision='true training labels' if a.dataset=='cvct' else 'none; state regression only, no pseudo-labels',
        selection='mean per-trajectory position RMSE, validation first600, exclude first2',
        training_noise_seed=21000, validation_noise_seed=31000, unit=unit,
        adaptation='plain EnsKNets, independent experts, no IMM mixing or attention',
        source_sha256=hashlib.sha256((ROOT.parent/'reproductions/mari_snidaro_2026/model.py').read_bytes()).hexdigest(),
        test_evaluated=False, phase='integration; budget not yet matched across methods')
    dump(out/'protocol.json', protocol)
    pos = list(spec.position)
    started = time.time()

    def score(predict):
        with torch.inference_mode():
            return float(np.mean([float((predict(r)[:,2:,pos]-r['x'][None,:600, pos][:,2:]).square().sum(-1).mean().sqrt()*unit) for r in va]))

    def fit(net, folder, loss_fn, predict, lr, architecture=None):
        folder.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
        history, best = [], float('inf')
        for step in range(a.steps+1):
            if step % 100 == 0 or step == a.steps:
                net.eval()
                value = score(predict)
                if not np.isfinite(value):
                    raise FloatingPointError('Nonfinite validation; retain failed run')
                history.append(dict(step=step, validation_rmse_m=value, loss=None if step==0 else float(loss.detach())))
                if value < best:
                    best = value
                    state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                    ck = state if architecture is None else dict(architecture=architecture,state=state,selected_step=step,validation_rmse_m=value,protocol=protocol)
                    torch.save(ck, folder/'weights.pt')
                dump(folder/'training.json', dict(history=history, finished=step==a.steps))
                print(folder.name, history[-1], flush=True)
            if step == a.steps:
                break
            net.train()
            length = 16 if step<300 else 32 if step<600 else 64 if step<1000 else 128
            loss = loss_fn(length)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),10)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
        ck = torch.load(folder/'weights.pt', map_location=a.device, weights_only=False)
        net.load_state_dict(ck if architecture is None else ck['state'])
        net.eval()

    experts = []
    for i, A in enumerate(spec.a):
        net = reference.GainExpert(A, spec.h, spec.q/unit**2, spec.r/unit**2).to(a.device)
        def loss_fn(length):
            b = sample(tr, rng, length, a.batch)
            return (expert_rollout(net,b['y'],unit)[:,8:]-b['x'][:,8:]).square().sum(-1).mean()
        fit(net,out/f'expert{i}',loss_fn,lambda r:expert_rollout(net,r['y'][None,:600],unit),1e-4)
        net.requires_grad_(False)
        experts.append(net)
    with torch.inference_mode():
        cache = [torch.stack([expert_rollout(net,r['y'][None],unit)[0] for net in experts],1) for r in tr]
        valcache = [torch.stack([expert_rollout(net,r['y'][None,:600],unit)[0] for net in experts],1) for r in va]
    cache = [c.clone() for c in cache]
    valcache = [c.clone() for c in valcache]
    baseline = torch.stack([(e.mean(1)[8:]-r['x'][8:]).square().sum(-1).mean() for e,r in zip(cache,tr)]).mean().clamp_min(1e-12)
    fusion = Fusion(len(experts)).to(a.device)
    def fusion_loss(length):
        b = sample(tr,rng,length,a.batch,cache)
        est,logits = fusion(b['experts'],b['y'])
        value = (est[:,8:]-b['x'][:,8:]).square().sum(-1).mean()/baseline
        if 'mode' in b:
            value = value + .1*torch.nn.functional.cross_entropy(logits[:,8:].flatten(0,1),b['mode'][:,8:].flatten())/np.log(len(experts))
        return value
    by_id = {id(r):e for r,e in zip(va,valcache)}
    fit(fusion,out,fusion_loss,lambda r:fusion(by_id[id(r)][None],r['y'][None,:600])[0],5e-4,'ensknets_plain_v1')
    (out/'COMPLETE').write_text('Training complete; validation-only checkpoint.\n')
    dump(out/'timing.json',dict(seconds=time.time()-started))


def evaluate(a):
    spec, _, validation, test, _ = load(a.dataset, BASE)
    source = a.checkpoint_dir or a.output_root/f'{a.dataset}_ensknets_seed{a.seed}'
    predict = Predictor(source,spec,a.device)
    records = validation if a.action=='validate' else test
    dest = a.output_root/f'{a.dataset}_ensknets_seed{a.seed}'
    dest.mkdir(parents=True,exist_ok=True)
    output = dest/('validation.json' if a.action=='validate' else 'evaluation.json')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    rows = []
    for i, rec in enumerate(records):
        for trial in range(3 if a.dataset=='mujoco' and a.action=='evaluate' else 1):
            seed = (31000+i) if a.action=='validate' else 81000+100*i+trial
            y = observation(rec,spec,seed)
            start = time.perf_counter()
            est = predict(y)
            elapsed = time.perf_counter()-start
            failure = None
            if not np.isfinite(est).all():
                failure = 'nonfinite estimate'
            metrics = {} if failure else trajectory_metrics(rec['x'][:,spec.position],est[:,spec.position],2)
            rows.append(dict(trajectory_index=i,trial=trial,trajectory_sha256=hashlib.sha256(np.ascontiguousarray(rec['x']).tobytes()).hexdigest(),seconds=elapsed,metrics=metrics,failure=failure))
            if i==0 and trial==0:
                np.savez_compressed(dest/('validation_example.npz' if a.action=='validate' else 'example.npz'),truth=rec['x'],observations=y,estimate=est,position=np.array(spec.position))
    dump(output,dict(dataset=a.dataset,method='ensknets',seed=a.seed,selected_step=predict.checkpoint['selected_step'],phase='validation' if a.action=='validate' else 'explicit test evaluation',checkpoint_dir=str(source.resolve()),rows=rows))
    if a.action=='evaluate':
        (dest/'EVALUATED').write_text('Complete, all test trials retained.\n')
    print(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','validate','evaluate'])
    p.add_argument('--dataset',required=True,choices=['cvct','mujoco'])
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--checkpoint-dir',type=Path)
    p.add_argument('--output-root',type=Path,default=ROOT/'runs/ensknets')
    a = p.parse_args()
    if a.steps<1 or a.batch<1:
        p.error('steps and batch must be positive')
    if a.action=='train' and a.checkpoint_dir:
        p.error('--checkpoint-dir is for validation/evaluation only')
    torch.set_num_threads(1)
    if a.action=='train':
        train(a)
    else:
        evaluate(a)


if __name__=='__main__':
    main()
