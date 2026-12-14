"""Validation curves include discarded checkpoints."""
import sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(root):
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for tag,name,col,mark in [('gyro','Gyro R','#176B87','^'),('gps','GPS R','#b94634','s'),('both','Both R','#D28C2D','x'),('pi','Transition','#0d9488','o'),('full','Joint','#3F377C','+')]:
        logs=[json.loads(p.read_text()) for p in sorted(root.glob(tag+'_*/history.json'))]
        assert len(logs)==3 and all(r[-1]['step']==240 for r in logs)
        steps=[item['step'] for item in logs[0]]
        ax=axes[int(tag in ('gps','both','full'))]
        values=np.array([[item['validation']['rmse'] for item in r] for r in logs])
        for v in values:ax.plot(steps,v,lw=.7,alpha=.24,color=col)
        ax.plot(steps,values.mean(0),color=col,marker=mark,ms=4,lw=1.5,label=name,ls='--' if tag=='both' else '-')
    for ax,t in zip(axes,['(a) Fixed GPS covariance','(b) Learned GPS covariance']):
        ax.set_title(t,fontsize=10)
        ax.set(xticks=steps,xlabel='Training updates',ylabel='Validation RMSE / m')
        ax.axhline(values[0,0],c='#666666',lw=.8,ls=':')
        ax.grid(axis='y',alpha=.2,ls='--');ax.legend(frameon=False)
    for ext in ('png','pdf'):fig.savefig(root/f'validation.{ext}',dpi=300,bbox_inches='tight')
if __name__=='__main__':plot(Path(sys.argv[1]))
