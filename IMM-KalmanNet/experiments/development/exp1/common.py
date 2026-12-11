"""Development-only CV/CT training; frozen benchmark files are not modified."""
from pathlib import Path
import sys,json
EXPERIMENTS=Path(__file__).resolve().parents[2]
SUITE=EXPERIMENTS/'comparison_suite';sys.path.insert(0,str(SUITE))
# Name this module differently from suite/common in the entry scripts.
import importlib.util
spec=importlib.util.spec_from_file_location('suite_shared_common',SUITE/'common.py');shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
CONFIG=json.loads(Path(__file__).with_name('config.json').read_text())
RUN=SUITE/'runs'/CONFIG['experiment']

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temporary.replace(path)
