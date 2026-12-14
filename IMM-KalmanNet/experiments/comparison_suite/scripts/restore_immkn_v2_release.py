"""Restore an immutable release into original ignored runs paths; never overwrite differences."""
import argparse,hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,default=ROOT/'releases/mac_immkn_v2_20261214');a=p.parse_args();release=a.release.resolve()
    hashes=json.loads((release/'SHA256.json').read_text());mapping=json.loads((release/'SOURCE_INDEX.json').read_text())
    for relative,expected in hashes.items():
        src=(release/relative).resolve()
        if not src.is_relative_to(release) or hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError('Bad archive: '+relative)
    for row in mapping['artifacts']:
        source=release/row['archived'];dest=(ROOT/row['original']).resolve()
        if not dest.is_relative_to((ROOT/'runs').resolve()):raise ValueError('Unsafe restore path')
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=row['sha256']:raise FileExistsError('Existing different file: '+str(dest))
    copied=skipped=0
    for row in mapping['artifacts']:
        source=release/row['archived'];dest=ROOT/row['original']
        if dest.exists():skipped+=1;continue
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);copied+=1
    print('Restored',copied,'files;',skipped,'already identical; no training started.')


if __name__=='__main__':main()
