"""Full test trajectory, causal regime proxies and error over the entire recording."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

def plot(root):
    z=np.load(root/'2013-04-05.npz')
    t=np.arange(len(z['z']));X=z['z'][:,::-1]
    missing=~np.isfinite(z['gps']).all(1)
    edge=np.diff(np.r_[0,missing,0])
    intervals=list(zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)))
    start,end=max(intervals,key=lambda ab:ab[1]-ab[0])
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(3,1,figsize=(10,7.4),gridspec_kw={'height_ratios':[2.6,1,1.45]},layout='constrained')
    a,b,c=ax
    colors=['#984984','#31597c','#d37719']
    labels=['Low speed','Low yaw rate','Turning']
    p=np.array(colors)[z['mode']]
    a.add_collection(LineCollection(np.stack((X[:-1],X[1:]),axis=1),colors=p,lw=1.15))
    for j in [0,2]:
        a.scatter(*X[1:][z['mode']==j].T,s=4,c=colors[j],zorder=4)
    a.plot(*X[start:end].T,c='#e1bc69',lw=7,zorder=0)
    a.autoscale();a.set_aspect('equal')
    a.set(xlabel='East / m',ylabel='North / m')
    a.set_title('(a) NCLT   2013-04-05    |    Reference trajectory with sensor-derived motion regimes',loc='left',fontsize=10)
    handles=[Line2D([],[],color=color,lw=2,label=label) for color,label in zip(colors,labels)]
    handles.append(Line2D([],[],color='#e1bc69',lw=5,label='Longest GPS gap'))
    a.legend(handles=handles,frameon=False,loc='center left',bbox_to_anchor=(1,.5))
    for a0,b0 in intervals:
        if b0-a0>1:
            for ax0 in [b,c]:ax0.axvspan(a0,b0,color='#fbe4af',alpha=.65,zorder=0,lw=0)
    for tag,title,col in [('regime','Gaussian','#b44839'),('regime_robust','Robust online','#0f4c81'),
                         ('regime_robust_smooth','Offline RTS','#0d9488')]:
        err=np.linalg.norm(z[tag]-z['z'],axis=1)
        for ax0 in (b,c):ax0.plot(t,err,color=col,lw=1 if ax0 is b else 1.5,label=title)
    b.set_xlim(0,t[-1]);b.set_title('(b) Full recording    |    Shading indicates GPS gaps longer than 1 s',loc='left',fontsize=10)
    b.legend(frameon=False,ncol=3,loc='upper right')
    c.set_xlim(start-75,end+90)
    c.set_title('(c) Longest gap    |    Last GPS fix before the gap has a 1.75 km position error',loc='left',fontsize=10)
    c.text((start+end)/2,60,f'No valid GPS for {end-start} s',ha='center')
    for ax0 in [b,c]:
        ax0.set(xlabel='Time / s',ylabel='Position error / m',ylim=(0,115))
        ax0.grid(axis='y',ls='--',alpha=.25)
    for ext in ['pdf','png']:fig.savefig(root/f'raw_comparison.{ext}',dpi=300,bbox_inches='tight')
if __name__=='__main__':plot(Path(sys.argv[1]))
