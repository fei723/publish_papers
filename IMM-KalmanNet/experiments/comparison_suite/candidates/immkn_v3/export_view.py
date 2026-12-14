"""Run from comparison_suite: python -m candidates.immkn_v3.export_view DATA CHECKPOINT_ROOT OUTPUT.html"""
from pathlib import Path
import json,sys
import torch
from .pilot import dataset,setup,tr
from .model import V3,tensor

@torch.no_grad()
def replay(robot,root):
    src=root/('nclt' if robot else 'cvct/17')
    step=json.loads((src/'validation.json').read_text())['trained']['17']
    if robot:
        name='2013-02-23'
        (m,g,_,_),_=tr.load(name)
        start,end=2044,2304
        args=tensor(g[:end+1])[None],tensor(m[:5*end+1])[None]
    else:
        spec,(_,val,_),_=dataset('cvct')
        name,g=val[0][:2]
        start,end=2,599
        args=tensor(g[:end+1])[None],
    net=V3.from_weights(src/f'17_{step}.pt',**({'R':R} if robot else {'s':spec}))
    net.eval()
    rows=[]
    def head(layer,x,y):
        d=y[0].tanh()
        pi=(net.pi.log()+d[1:].reshape_as(net.pi)).softmax(-1)
        rows.append(dict(q=d[0].exp().item(),pi=pi.tolist()))
    def gru(layer,x,y):
        h=y[0]
        rows[-1].update(f=x[0][0].sinh().tolist(),h=h.tolist())
    def rhead(layer,x,y):
        rows[-1]['r']=y[0].tanh().exp().tolist()
    for module,hook in [(net.head,head),(net.gru,gru),(net.rhead,rhead)]:
        module.register_forward_hook(hook)
    x,u,_,_=net(*args)
    for k,row in enumerate(rows):
        row.update(x=x[0,k].tolist(),u=u[0,k].tolist())
    return dict(legacy=net.legacy_f3,name=str(name),step=step,start=start,params=sum(p.numel() for p in net.parameters()),rows=rows[start-(1 if robot else 2):])

if __name__=='__main__':
    torch.set_num_threads(1)
    data,root,dest=map(Path,sys.argv[1:])
    R=setup(data)
    blob=json.dumps([replay(True,root),replay(False,root)],allow_nan=False,separators=(',',':'))
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(Path(__file__).with_name('view.html').read_text().replace('/*REPLAY*/null',blob))
