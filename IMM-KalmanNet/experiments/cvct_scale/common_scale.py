from data import root,here,spec
import torch,numpy as np,json
from tasks.core_matrix.models import build,reference,normalize
from tasks.core_matrix.data import Task
import candidates
candidates.__path__.insert(0,str(here.parent/'comparison_suite/candidates'))
from candidates.immkn_v3.model import V3
torch.set_num_threads(1)
task=Task("cvct",spec,{}, {},False,np.sqrt(150.))
def read(split,n=None):
    return torch.from_numpy(np.load(root/(split+'.npy'),mmap_mode='c')[:n])
def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,indent=2))
    tmp.replace(path)
def score(folder,r):
    arr=r.detach().double().cpu().numpy()
    assert arr.shape==(1000,) and np.isfinite(arr).all()
    dump(folder/'test.json',dict(mean=float(arr.mean()),by_trajectory=arr.tolist()))
    print(folder.name,'test RMSE',arr.mean(),flush=True)
def err(x,t):
    return (x[..., [0,2]]-t[..., [0,2]]).square().sum(-1).mean(1).sqrt()
if __name__=='__main__':
    import sys
    key=sys.argv[1]
    dest=root/key
    dest.mkdir(exist_ok=True)
    model=build(task,key,seed=17).double().eval()
    scores=[]
    with torch.no_grad():
        for z in read('test').split(100):
            y,t,_=normalize(task,z[:,:,4:6],z[:,:,:4])
            x=model(y,torch.ones(y.shape[:2],dtype=torch.bool))[0]
            scores.append(err(x[:,2:],t[:,2:])*task.unit)
            print(len(scores)*100,flush=True)
    score(dest,torch.cat(scores))
