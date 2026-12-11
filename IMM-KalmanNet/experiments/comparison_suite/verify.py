"""Verify immutable official sources and independently partitioned trajectory content."""
import hashlib,json
import numpy as np
from common import ROOT,BASE,load

def main():
    sources=json.loads((ROOT/'SOURCES.json').read_text());checked=0
    for name,info in sources.items():
        for file,digest in info['sha256'].items():
            assert hashlib.sha256((ROOT/'vendor'/name/file).read_bytes()).hexdigest()==digest,(name,file)
            checked+=1
    datasets={}
    for kind in ['cvct','rml','mujoco']:
        spec,tr,val,test,meta=load(kind,BASE);part={}
        for name,records in [('train',tr),('validation',val),('test',test)]:
            part[name]=[dict(id=str(r['id']),samples=len(r['x']),truth_sha256=hashlib.sha256(np.ascontiguousarray(r['x']).tobytes()).hexdigest()) for r in records]
        hashes={name:{r['truth_sha256'] for r in rows} for name,rows in part.items()}
        assert not hashes['train']&hashes['validation'] and not hashes['train']&hashes['test'] and not hashes['validation']&hashes['test']
        datasets[kind]=dict(splits=part,position=list(spec.position),state_dimension=spec.h.shape[1],observation_dimension=spec.h.shape[0],content_disjoint=True)
    out=ROOT/'reports';out.mkdir(exist_ok=True);(out/'data_and_source_audit.json').write_text(json.dumps(dict(official_source_files_verified=checked,datasets=datasets),indent=2)+'\n');print('Official files verified:',checked,'; all three datasets content-disjoint')
if __name__=='__main__':main()
