"""Reproduce all validation figures from bundled validation arrays. No test data."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'figures'
results=root/'results'
blue,red,green,gray,shade='#0f508c','#b74b26','#197561','#697688','#fae6b9'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8.3,'axes.labelsize':8.5,
    'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,
    'axes.axisbelow':True,'axes.grid':True,'grid.color':'#dde3e9',
    'grid.linewidth':.55,'grid.linestyle':'--','axes.linewidth':.75,
    'axes.labelcolor':'#1b3447','axes.edgecolor':'#475967','xtick.labelsize':7.7,
    'ytick.labelsize':7.7,'legend.fontsize':8,'legend.frameon':False})
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def data(name):
    with np.load(results/(name+'.npz')) as z:return dict(z)
def error(d,k):return np.linalg.norm(d[k]-d['truth'],axis=-1)
def moving(x,n):
    total=np.r_[0,np.cumsum(x*x)];j=np.arange(1,len(x)+1);i=np.maximum(0,j-n)
    return np.sqrt((total[j]-total[i])/(j-i))
def key(fig,extra):
    h=[Line2D([],[],color=red,ls='--',lw=1.35,label='Analytical initialization'),
       Line2D([],[],color=blue,lw=1.5,label='Trained IMM-KN')]
    fig.legend(handles=h+extra,ncol=4,loc='upper center',bbox_to_anchor=(.5,1),columnspacing=1.3,handlelength=2)
def title(ax,t):
    ax.set_title(t,loc='left',fontsize=8.7,fontweight='bold',pad=5)
def pairs():
    with (results/'validation.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(6.55,2.52),gridspec_kw={'width_ratios':[1.1,.9,1.15]})
    fig.subplots_adjust(left=.075,bottom=.25,top=.79,right=.99,wspace=.38)
    for i,(ax,bank) in enumerate(zip(axes,['CV/CT','MuJoCo','NCLT'])):
        d=[r for r in rows if r['dataset']==bank]
        if i==2:d.sort(key=lambda r:(['All','Turn','Outage'].index(r['subset']),r['record']))
        units='mm' if i==1 else 'm'
        y=[(float(r['compact_m'])-float(r['analytical_m']))*(1000 if i==1 else 1) for r in d]
        ax.axhline(0,lw=.85,color='#364960');ax.grid(axis='x',visible=False)
        for j,v in enumerate(y):
            color=blue if v<0 else red
            ax.plot([j,j],[0,v],c=color,lw=1.4)
            ax.scatter([j],[v],s=19,marker='o' if v<0 else '^',color=color,zorder=3)
        ax.set_xticks(range(len(d)),[r['record'] if i<2 else r['record'][5:7]+'/'+r['record'][8:] for r in d])
        ax.set_xlim(-.55,len(d)-.45);ax.margins(y=.13)
        ax.set_ylim(min(0,ax.get_ylim()[0]),max(ax.get_ylim()[1],.035))
        title(ax,'('+chr(97+i)+') '+bank+' ('+units+')')
        if i<2:ax.set_xlabel('Validation trial' if i==1 else 'Validation trajectory')
        else:
            ax.tick_params(axis='x',labelsize=6.5,rotation=48)
            for j,label in enumerate(['All','Turn','Outage']):
                ax.text(2*j+.5,-.31,label,ha='center',transform=ax.get_xaxis_transform(),fontsize=7.4)
                if j:ax.axvline(2*j-.5,ls=':',lw=.7,c='#718392')
    fig.legend(handles=[Line2D([],[],ls='',marker=m,color=c,label=l,markersize=5)
              for m,c,l in [('o',blue,'Lower RMSE'),('^',red,'Higher RMSE')]],ncol=2,loc='upper center')
    save(fig,'validation')
def estimation(bank):
    ds=data(bank); d={k:(v if k=='t' else v[0]) for k,v in ds.items()}
    cv=bank=='cvct'
    t=d['t'];events=t[1:][np.diff(d['mode'])!=0]
    fig=plt.figure(figsize=(6.55,4.15))
    grid=fig.add_gridspec(2,2,left=.105,right=.98,bottom=.115,top=.84,hspace=.66,wspace=.34,
                          width_ratios=[.84,1.45])
    a=fig.add_subplot(grid[:,0]);b=fig.add_subplot(grid[0,1]);c=fig.add_subplot(grid[1,1])
    key(fig,[Line2D([],[],color=green,ls=':',lw=1.5,label='Reference'),
             Line2D([],[],marker='.',ls='',color=gray,label='Observation')])
    def xy(ax,sl):
        ax.scatter(*d['obs'][sl].T,c=gray,alpha=.55,s=5,lw=0)
        for k,col,ls,w in [('initial',red,'--',1.1),('trained',blue,'-',1.35),('truth',green,':',1.45)]:
            ax.plot(*d[k][sl].T,color=col,ls=ls,lw=w)
        ax.set_aspect('equal',adjustable='box')
        ax.set(xlabel='X (m)',ylabel='Y (m)')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    xy(a,slice(None))
    title(a,'(a) Planar trajectory')
    limit=100 if cv else 40
    ix=t<=limit
    for ax in (b,c):
        for x in events[events<=limit]:
            ax.axvline(x,lw=.7,ls=(0,(3,2)),c='#8795a3',zorder=0)
        ax.set_xlim(0,limit)
    for k,col,ls in [('initial',red,'--'),('trained',blue,'-')]:
        v=error(d,k)*(1 if cv else 1000)
        b.plot(t[ix],moving(v,5)[ix],c=col,lw=1.25,ls=ls)
    b.set_ylabel('RMSE ('+('m' if cv else 'mm')+')')
    b.set_ylim(bottom=0);b.set_xlabel('Time (s)')
    title(b,'(b) Trailing position RMSE')
    if cv:
        c.step(t[ix],d['mode'][ix],where='post',c=green,ls=':',lw=1.4)
        for k,col,ls in [('mu0',red,'--'),('mu',blue,'-')]:
            c.plot(t[ix],d[k][ix,1],c=col,ls=ls,lw=1.15)
        c.set(ylabel='CT weight',ylim=(-.06,1.06),yticks=[0,.5,1])
        title(c,'(c) CT weight and mode indicator')
    else:
        for i,(color,style,name) in enumerate(zip([green,'#865aa4','#bc7620','#374760'],['-','--','-.',':'],['CV','CT+','CT−','Damped'])):
            c.plot(t,d['mu'][:,i],c=color,ls=style,lw=1.15,label=name)
        c.set(ylabel='Mode weight',ylim=(-.025,1.05),yticks=[0,.5,1])
        title(c,'(c) Trained mode weights')
        c.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.36),columnspacing=1,handlelength=1.5,fontsize=7.1)
    c.set_xlabel('Time (s)')
    save(fig,bank)

def nclt():
    fig,axes=plt.subplots(2,2,figsize=(6.55,4.25))
    fig.subplots_adjust(left=.089,right=.99,bottom=.12,top=.85,wspace=.22,hspace=.72)
    key(fig,[Patch(facecolor=shade,label='GPS outage')])
    for j,day in enumerate(['2013-01-10','2013-02-23']):
        d=data(day);t=d['t'];miss=~np.isfinite(d['obs']).all(1)
        z=np.diff(np.r_[0,miss,0]);gaps=[(t[i],t[l-1]+1) for i,l in zip(np.flatnonzero(z==1),np.flatnonzero(z==-1))]
        lo,hi=max(gaps,key=lambda v:v[1]-v[0])
        for i,ax in enumerate(axes[:,j]):
            scale=1 if i else 60
            for x,y in gaps:ax.axvspan(x/scale,y/scale,color=shade,lw=0,zorder=0)
            for k,col,ls in [('initial',red,'--'),('trained',blue,'-')]:
                ax.plot(t/scale,error(d,k),color=col,ls=ls,lw=1.05 if i else .75)
            ax.set_xlim((lo-30,hi+30) if i else (0,t[-1]/60))
            ax.set_ylim(bottom=0)
            title(ax,'('+chr(97+i*2+j)+') '+(day if not i else f'Outage: {hi-lo} s'))
            if j==0:ax.set_ylabel('Position error (m)')
            ax.set_xlabel('Time (s)' if i else 'Time (min)')
            if i:
                within=(t>=lo-30)&(t<=hi+30)
                ax.set_ylim(0,1.12*max(error(d,k)[within].max() for k in ['initial','trained']))
            ax.xaxis.set_major_locator(MaxNLocator(5))
    save(fig,'nclt')
if __name__=='__main__':
    pairs()
    for bank in ('cvct','mujoco'):estimation(bank)
    nclt()
