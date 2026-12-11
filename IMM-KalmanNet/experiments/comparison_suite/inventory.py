"""Hash frozen assets separately from the editable benchmark working code."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXCLUDED = {'__pycache__', '.pytest_cache', '.venv'}
FROZEN = {'vendor', 'inputs', 'reference_code', 'references', 'releases', 'adapters'}


def hashes(base, omit=()):
    return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(base.rglob('*'))
            if p.is_file() and not EXCLUDED.intersection(p.relative_to(base).parts)
            and p.relative_to(base).parts[0] not in omit}


def write_release_manifest(release):
    records = hashes(release, {'SHA256.json'})
    (release / 'SHA256.json').write_text(json.dumps(records, indent=2) + '\n')


def write_inventories():
    all_records = hashes(ROOT, {'runs', 'SHA256.json', 'FROZEN_SHA256.json'})
    frozen = {p: h for p, h in all_records.items()
              if Path(p).parts[0] in FROZEN or p in {'protocol.json', 'SOURCES.json'}}
    (ROOT / 'FROZEN_SHA256.json').write_text(json.dumps(frozen, indent=2) + '\n')
    all_records['FROZEN_SHA256.json'] = hashlib.sha256((ROOT / 'FROZEN_SHA256.json').read_bytes()).hexdigest()
    (ROOT / 'SHA256.json').write_text(json.dumps(all_records, indent=2) + '\n')
    return len(frozen), len(all_records)


if __name__ == '__main__':
    print('Frozen/current files:', *write_inventories())
