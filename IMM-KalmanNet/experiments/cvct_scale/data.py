import os,sys,json,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
old=Path(os.getenv("OLD",here.parents[3]/"publish_papers_core_full_20261211/IMM-KalmanNet/experiments/comparison_suite")).resolve()
sys.path.insert(0,str(old))
from tasks.core_matrix.compact import read_spec,observation,DATA
from tasks.core_matrix.synthetic import generate
spec=read_spec(DATA/'cvct')
root=Path(os.environ["OUT"]).resolve()
splits={'train':(2000,40000,21000,1),'validation':(200,50000,31000,1),'test':(1000,70000,81000,100)}
def sample(seeds):
    i,j=seeds
    x,m=generate(spec.a,2500,i)
    y=observation(dict(x=x),spec,j)
    return np.column_stack((x,y,m))
if __name__=='__main__':
    from multiprocessing import Pool
    manifest={}
    seen=set()
    with Pool(6) as pool:
        for name,(n,s,o,stride) in splits.items():
            seeds=[(s+i,o+i*stride) for i in range(n)]
            keys={k for pair in seeds for k in pair}
            assert len(keys)==2*n and not keys&seen
            seen.update(keys)
            path=root/(name+'.npy')
            if not path.exists():
                tmp=path.with_suffix('.tmp')
                a=np.lib.format.open_memmap(tmp,mode='w+',dtype='float64',shape=(n,2500,7))
                for i,row in enumerate(pool.imap(sample,seeds)):
                    assert np.isfinite(row).all()
                    a[i]=row
                del a
                tmp.replace(path)
            with path.open('rb') as f: digest=hashlib.sha256(f.read()).hexdigest()
            manifest[name]=dict(seeds=seeds,sha256=digest)
            print(name,n,digest,flush=True)
    (root/'data.json').write_text(json.dumps(manifest))
