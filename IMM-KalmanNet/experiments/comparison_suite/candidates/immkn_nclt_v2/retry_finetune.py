"""Run the corrected NCLT stage two for the three archived distillation seeds."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

SEEDS = (17, 29, 41)
VARIANTS = ('distill_only', 'distill_finetuned')


def run(previous, output):
    checkpoints = {
        seed: previous / f'immkn_seed{seed}' / 'distill.pt' for seed in SEEDS
    }
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    statuses = {}
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    jobs = {}
    try:
        for seed, checkpoint in checkpoints.items():
            cmd = [
                'nice', '-n', '10', sys.executable, '-u', '-m',
                'candidates.immkn_nclt_v2.matrix_train', '--method', 'immkn',
                '--seed', str(seed), '--init-distill', str(checkpoint),
                '--output', str(output / f'immkn_seed{seed}'),
            ]
            with (output / f'seed{seed}.log').open('w') as log:
                jobs[seed] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            statuses = {seed: job.poll() for seed, job in jobs.items()}
            temporary = output / 'STATUS.tmp'
            temporary.write_text(json.dumps(statuses, indent=2) + '\n')
            temporary.replace(output / 'STATUS.json')
            if all(code is not None for code in statuses.values()):
                break
            time.sleep(5)
    finally:
        for job in jobs.values():
            if job.poll() is None:
                job.terminate()
    result = {}
    for variant in VARIANTS:
        conditions = {}
        for seed in SEEDS:
            for path in (output / f'immkn_seed{seed}' / variant).glob('*/evaluation.json'):
                conditions.setdefault(path.parent.name, {})[seed] = json.loads(path.read_text())
        result[variant] = {}
        for condition, reports in conditions.items():
            scores = [report['mean_date_rmse_m'] for report in reports.values()]
            comparable = len(scores) == len(SEEDS) and all(score is not None for score in scores)
            result[variant][condition] = {
                'seeds': reports,
                'mean_rmse_m': statistics.mean(scores) if comparable else None,
                'seed_sd_m': statistics.stdev(scores) if comparable else None,
            }
    (output / 'SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
    return int(any(statuses.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.exit(run(args.previous.resolve(), args.output.resolve()))
