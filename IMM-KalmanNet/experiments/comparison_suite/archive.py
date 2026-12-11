"""Create a named release without overwriting an earlier experiment."""
import argparse
import shutil
from pathlib import Path
from inventory import ROOT, write_release_manifest, write_inventories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='New release directory name, e.g. immkn_v2_seed17')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--reports', type=Path, default=ROOT / 'reports')
    args = parser.parse_args()
    if args.name in {'.', '..'} or Path(args.name).name != args.name:
        parser.error('--name must be a single directory name')
    if not args.runs.is_dir() or not args.reports.is_dir():
        parser.error('Both --runs and --reports must exist before archiving')
    release = ROOT / 'releases' / args.name
    release.mkdir(parents=True, exist_ok=False)
    shutil.copytree(args.runs, release / 'runs')
    shutil.copytree(args.reports, release / 'reports')
    shutil.copy2(ROOT / 'SOURCES.json', release / 'SOURCES.json')
    active=ROOT / 'configs/active_training_protocol.json'
    shutil.copy2(active if active.exists() else ROOT / 'protocol.json', release / 'protocol.json')
    shutil.copy2(ROOT / 'protocol.json', release / 'historical_pilot_protocol.json')
    shutil.copytree(ROOT / 'configs', release / 'configs')
    write_release_manifest(release)
    frozen, total = write_inventories()
    print('Archived:', release, '; frozen files:', frozen, '; checkpoint files:', total)


if __name__ == '__main__':
    main()
