"""Give KNet/Split access to the same analytical teacher and date splits."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from .data import load
from .matrix_train import infer
from .model import rollout
from .run import batches, dump
from .single import Single


def targets(clips, spec):
    y = np.stack([c['y'] for c in clips])
    controls = np.stack([c['controls'] for c in clips])
    with torch.inference_mode():
        pred = rollout(y, spec, controls=controls)['x'][..., :2].cpu().numpy()
    return dict(y=y, controls=controls, x=pred)


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    spec, splits, source = load()
    a.output.mkdir(parents=True, exist_ok=False)
    train_set = targets(batches(splits['train'], 256, 3), spec)
    val_set = targets(batches(splits['validation'], 256, 3), spec)
    model = Single(spec, a.method)
    groups = model.parameter_groups()
    optimizers = [torch.optim.Adam(g, lr=1e-4) for g in groups]
    denominator = float(np.trace(spec.r))
    best = float('inf')
    history = []
    saved = None
    for step in range(a.updates + 1):
        if step % a.eval_every == 0 or step == a.updates:
            try:
                with torch.inference_mode():
                    estimate = infer(a.method, model, val_set, spec)
                    residual = estimate[:, 8:, :2] - torch.as_tensor(val_set['x'][:, 8:], dtype=estimate.dtype)
                    score = float(residual.square().sum(-1).mean() / denominator)
            except FloatingPointError:
                score = float('inf')
            if np.isfinite(score) and score < best:
                best = score
                saved = copy.deepcopy(model.state_dict())
                torch.save(dict(state=saved, method=a.method, seed=a.seed, updates=a.updates,
                                selected_update=step, data_sha256=source['sha256']),
                           a.output/'teacher.pt')
            row = dict(step=step, teacher_validation_loss=score if np.isfinite(score) else None)
            history.append(row)
            dump(a.output/'teacher_history.json', history)
            print(a.method, a.seed, row, flush=True)
        if step == a.updates:
            break
        idx = rng.integers(0, len(train_set['y']), 8)
        # Restart every clip from valid observed GPS. The causal teacher
        # continues from the beginning of the original 256-s reference clip.
        clips = []
        for i in idx:
            y = train_set['y'][i]
            valid_starts = np.flatnonzero(np.isfinite(y[:len(y)-63]).all(-1))
            begin = int(rng.choice(valid_starts))
            part = {k: data[i, begin:begin+64].copy() for k,data in train_set.items()}
            origin = part['y'][0].copy()
            part['y'] -= origin
            part['x'] -= origin
            clips.append(part)
        batch = {k: np.stack([c[k] for c in clips]) for k in train_set}
        active = step % len(groups)
        for j, group in enumerate(groups):
            for param in group:
                param.requires_grad_(j == active)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        estimate = infer(a.method, model, batch, spec, training=True)
        residual = estimate[:, 8:, :2] - torch.as_tensor(batch['x'][:, 8:], dtype=estimate.dtype)
        loss = residual.square().sum(-1).mean() / denominator
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite teacher loss at update {step+1}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(groups[active], 1., error_if_nonfinite=True)
        optimizers[active].step()
    if saved is None:
        raise FloatingPointError('No finite teacher checkpoint')
    if not a.teacher_only:
        subprocess.run([sys.executable,'-u','-m','candidates.immkn_nclt_v2.matrix_train',
                        '--method',a.method,'--seed',str(a.seed),'--init-single',str(a.output/'teacher.pt'),
                        '--output',str(a.output/'finetune')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['knet','split'],required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=1200)
    parser.add_argument('--eval-every',type=int,default=100)
    parser.add_argument('--teacher-only',action='store_true')
    train(parser.parse_args())
