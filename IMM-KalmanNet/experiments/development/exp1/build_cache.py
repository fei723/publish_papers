"""Prepare shared observations and original causal IMM teacher targets once."""
import time,torch,numpy as np
from dataclasses import replace
from common import RUN,shared,dump,CONFIG
from revision.consistent_imm import filter_imm,spd
from revision.run_benchmark import reference_residuals

def main():
    torch.set_num_threads(1);RUN.mkdir(parents=True,exist_ok=True);cache=RUN/'training_cache.pt'
    if cache.exists():raise FileExistsError('Cache already exists; never overwrite')
    spec,tr,val,_,meta=shared.load('cvct',shared.BASE);result={'spec':spec,'metadata':meta};start=time.time()
    for name,records,seed in [('train',tr,21000),('validation',val,31000)]:
        collection=[]
        for i,rec in enumerate(records):
            y=shared.observation(rec,spec,seed+i);res,_=reference_residuals(rec,spec);q=spd(np.cov(res.T));factor=np.random.default_rng(seed+i).uniform(100/150,200/150)
            f,l=filter_imm(y,replace(spec,q=q,r=spec.r*factor),collect=True)
            collection.append(dict(x=rec['x'],y=y,features=f,labels=l))
            print(name,i+1,'/',len(records),'seconds',round(time.time()-start,1),flush=True)
        result[name]=collection
    torch.save(result,cache);dump(RUN/'cache_protocol.json',dict(config=CONFIG,source='frozen CVCT generator and input protocol',teacher='causal analytic IMM; offline trajectory Q and known injected R only for teacher labels',test_evaluated=False,seconds=time.time()-start,train=len(tr),validation=len(val)))
    print('CACHE_READY',cache,flush=True)
if __name__=='__main__':main()
