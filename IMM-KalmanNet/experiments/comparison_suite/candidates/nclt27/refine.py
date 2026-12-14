"""One boundary extension, using the winning transition from the validation grid."""
from pathlib import Path
import json,itertools,sys
from . import calibrate as c

def main(root):
    old=root/'p0'
    c.dest=root/'p0_refined';c.dest.mkdir(exist_ok=False)
    c.R=c.setup(root)
    c.banks={'nominal':None}
    prior=json.loads((old/'frozen.json').read_text())
    val={tuple(z['key']):z for z in json.loads((old/'grid.json').read_text())}
    methods=['IMM','Adaptive','EKF']
    assert all(prior[m+'_joint'][1:]==[.1,10.,'nominal','fixed'] for m in methods)
    grid=[(m,q,r,'nominal','fixed') for m,q,r in itertools.product(methods,[1.,.3,.1,.03,.01,.003],[3.,10.,30.,100.,300.])]
    c.save('protocol',dict(grid=grid,splits=c.tr.splits,rule='one extension, minimize macro validation RMSE, original transition fixed'))
    val.update(c.batch([k for k in grid if k not in val],'validation'))
    c.save('grid',[val[k] for k in grid])
    picks={m:min([k for k in grid if k[0]==m],key=lambda k:val[k]['mean']['rmse']) for m in methods}
    picks['Adaptive_shared']=('Adaptive',*picks['IMM'][1:])
    c.save('frozen',picks)
    print(picks,flush=True)
    test=c.batch(list(picks.values()),'test')
    c.save('results',{m:dict(validation=val[k]['mean']['rmse'],**test[k]) for m,k in picks.items()})
if __name__=='__main__':main(Path(sys.argv[1]))
