import importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;SUITE=HERE.parents[1]/'comparison_suite'
sys.path.insert(0,str(SUITE))
s=importlib.util.spec_from_file_location('enscvct_suite_common',SUITE/'common.py');shared=importlib.util.module_from_spec(s);s.loader.exec_module(shared)
paper=HERE.parents[1]/'reproductions/mari_snidaro_2026'
s=importlib.util.spec_from_file_location('enscvct_reference_model',paper/'model.py');reference=importlib.util.module_from_spec(s);sys.modules[s.name]=reference;s.loader.exec_module(reference)
CONFIG=json.loads((HERE/'config.json').read_text());CACHE=SUITE/'runs'/CONFIG['cache_source']/'training_cache.pt';RUN=SUITE/'runs'/CONFIG['experiment']


def dump(path,d):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)
