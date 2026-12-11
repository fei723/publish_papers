"""Single benchmark entry. Forwarded paths are relative to comparison_suite/."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUITE = ROOT / 'comparison_suite'


def check_layout(all_files=False):
    """Standard-library verification also runs on a Mac without PyTorch."""
    manifest_path = SUITE / ('SHA256.json' if all_files else 'FROZEN_SHA256.json')
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest.items():
        path = SUITE / relative
        if not path.resolve().is_relative_to(SUITE):
            raise ValueError('Manifest path escapes suite: ' + relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Changed or corrupt file: ' + relative)
    for name, target in {'artifacts': '../artifacts', 'reports': '../reports',
                         'data': '../data', 'runs': '../runs/legacy'}.items():
        link = ROOT / 'legacy' / name
        if not link.is_symlink() or os.readlink(link) != target:
            raise ValueError('Invalid legacy link: ' + str(link))
        if not link.resolve().is_relative_to(ROOT):
            raise ValueError('Legacy link escapes experiments')
        if name in {'artifacts', 'reports'} and not link.is_dir():
            raise ValueError('Missing shared archive: ' + name)
    methods = json.loads((SUITE / 'configs/methods.json').read_text())
    if {m['id'] for m in methods['fixed_baselines']} != {
        'IMM_calibrated', 'IMM_adaptive', 'IMM_mismatch', 'knet', 'split', 'ensknets'
    }:
        raise ValueError('Fixed baseline registry changed')
    print('Verified', len(manifest), 'files; six baselines; legacy paths valid.')
    print('Optional legacy raw data/runs may be absent in a fresh clone.')


def main():
    entries = {'core-check': ('core_check.py',), 'core-batch': ('core_batch.py',), 'core-summary': ('core_summary.py',), 'core': ('core_matrix.py',), 'train': ('run.py', 'train'), 'evaluate': ('run.py', 'evaluate'),
               'ensknets': ('run_ensknets.py',), 'candidate': ('run_candidate.py',), 'classical': ('run_classical.py',),
               'matrix': ('run_matrix.py',), 'select': ('select_checkpoints.py',),
               'verify': ('verify.py',), 'lorenz': ('lorenz.py',), 'datasets': ('sensor_datasets.py',), 'report': ('report.py',)}
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Examples: python benchmark.py check; python benchmark.py report --output /tmp/imm_figures; '
        'python benchmark.py candidate --help. See README.md.'))
    parser.add_argument('command', choices=['check', 'pilot', 'tests', *entries])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.arguments
    if extra[:1] == ['--']:
        extra = extra[1:]
    if args.command == 'check':
        p = argparse.ArgumentParser(description='Check immutable artifacts; no third-party packages needed')
        p.add_argument('--all', action='store_true', help='also verify the refactor checkpoint source inventory')
        check_layout(p.parse_args(extra).all)
        return
    environment = os.environ.copy()
    environment.setdefault('OPENBLAS_NUM_THREADS', '1')
    environment.setdefault('OMP_NUM_THREADS', '1')
    if args.command == 'pilot':
        if extra:
            parser.error('pilot accepts JOBS/STEPS environment settings; other commands expose individual stages')
        environment['PYTHON_BIN'] = sys.executable
        command = ['bash', 'run_pilot.sh']
    elif args.command == 'tests':
        command = [sys.executable, '-m', 'pytest', 'tests', *extra]
    else:
        if args.command == 'report' and not any(a == '--runs' or a.startswith('--runs=') for a in extra):
            extra = ['--runs', 'releases/pilot_20261211/selected', *extra]
        command = [sys.executable, *entries[args.command], *extra]
    raise SystemExit(subprocess.call(command, cwd=SUITE, env=environment))


if __name__ == '__main__':
    main()
