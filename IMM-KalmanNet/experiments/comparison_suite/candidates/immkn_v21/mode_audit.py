"""Agreement with sensor-based proxies is NOT ground-truth classification accuracy."""
import sys,csv
from pathlib import Path
import numpy as np

def audit(root):
    z=np.load(root/'2013-04-05.npz')
    m=z['mode'][1:] # predictions saved from frame 2
    groups={'analytic':[next(root.glob('raw_plain_*/initial.npz'))]}
    for tag in ['plain','kl','fixedq','fixedqkl']:
        fs=sorted(root.glob('raw_'+tag+'_*/selected.npz'))
        if len(fs)==3:groups[tag]=fs
    with (root/'mode_proxy.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['variant','mode_proxy','seconds','mean_probability_of_proxy','argmax_agreement','position_rmse'])
        for key,paths in groups.items():
            scores=[]
            for path in paths:
                d=np.load(path)
                err=np.linalg.norm(d['p']-z['z'][2:],axis=1)
                assert len(m)==len(err)
                scores.append([[d['u'][m==j,j].mean(),(d['u'][m==j].argmax(1)==j).mean(),
                                np.sqrt((err[m==j]**2).mean())] for j in range(3)])
            for i,name in enumerate(('low','straight','turn')):
                writer.writerow([key,name,(m==i).sum(),*np.mean(scores,axis=0)[i]])

if __name__=='__main__':audit(Path(sys.argv[1]))
