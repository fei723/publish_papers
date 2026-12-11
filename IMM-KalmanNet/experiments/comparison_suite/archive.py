"""Freeze the completed pilot without deleting earlier experiments or raw failures."""
import json,hashlib,shutil
from pathlib import Path
from common import ROOT

def main():
    release=ROOT/'releases/pilot_20261211';release.mkdir(parents=True,exist_ok=False)
    for path in (ROOT/'runs').iterdir():
        if path.is_dir():shutil.copytree(path,release/path.name)
        elif path.suffix in ['.json','.txt']:shutil.copy2(path,release/path.name)
    for name in ['protocol.json','SOURCES.json']:shutil.copy2(ROOT/name,release/name)
    shutil.copytree(ROOT/'reports',release/'reports')
    manifest={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.rglob('*') if f.is_file() and f.relative_to(ROOT).parts[0]!='runs' and '__pycache__' not in f.parts and '.pytest_cache' not in f.parts and f.name!='SHA256.json'}
    (ROOT/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Archived',len(manifest),'files',release)
if __name__=='__main__':main()
