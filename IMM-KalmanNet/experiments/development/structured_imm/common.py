from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
SUITE=HERE.parents[1]/'comparison_suite';sys.path.insert(0,str(SUITE))
# The shared suite module provides historical source import handling.
import importlib.util
s=importlib.util.spec_from_file_location('structured_suite_common',SUITE/'common.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
CONFIG=json.loads((HERE/'config.json').read_text());RUN=SUITE/'runs'/CONFIG['experiment']
CACHE=SUITE/'runs'/CONFIG['cache_source']/'training_cache.pt'


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
