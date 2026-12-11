"""Verify the portable experiment inputs; standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def verify(folder,boundary):
    records=json.loads((folder/'SHA256.json').read_text())
    for relative,expected in records.items():
        path=(folder/relative).resolve()
        if not path.is_relative_to(boundary.resolve()):
            raise ValueError('Manifest escapes dataset root: '+relative)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed dataset file: '+relative)
    print('Verified',len(records),'files:',folder)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full-robot',action='store_true');a=p.parse_args()
    verify(ROOT/'core_v1',ROOT)
    if a.full_robot:verify(ROOT/'thor_magni_robot_v1',ROOT)


if __name__=='__main__':main()
