"""Regenerate English test figures and tables from the attached record-level exports."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,ConnectionPatch
import json
root=Path(__file__).resolve().parents[1]
data=root/'results/repeated'
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':8.2,'axes.titlesize':9.5,'axes.titlepad':6,
 'axes.labelsize':9,'legend.fontsize':7.8,'axes.edgecolor':'#485462','axes.linewidth':.65,
 'axes.grid':True,'grid.color':'#cbd2d8','grid.linestyle':':','grid.linewidth':.55,
 'axes.axisbelow':True,'xtick.labelsize':7.6,'ytick.labelsize':7.6,'pdf.fonttype':42,'mathtext.fontset':'dejavuserif'})
def scores(bank):
    df=pd.read_csv(data/(bank+'.csv'))
    if bank=='nclt':return df
    ens=pd.read_csv(data/(bank+'_ens.csv'))
    assert set(map(tuple,ens[['seed','record','trial']].values))==set(map(tuple,df.loc[df.method=='ours',['seed','record','trial']].values))
    return pd.concat([df,ens],ignore_index=True)
ids=['IMM_calibrated','IMM_adaptive','IMM_mismatch','knet','split','ensknets','ours']
names=dict(zip(ids,['Calibrated IMM','Adaptive IMM','Mismatched IMM','KalmanNet','Split-KalmanNet','EnsKNets','IMM-KN']))
names.update(y='Observation',truth='Reference',init='Adaptive IMM-EKF (scaled)')
color=dict(zip(ids,['#B66B12','#87598D','#CF4938','#00866A','#548AAE','#A43870','#183F9D']))
color.update(y='#9299A2',truth='#161E27',init='#008674')
ls=dict(zip(ids,['--','-.','--',':',(0,(4,2,1,2)),(0,(5,2)),'-']),truth='-',init='-.')
short=['Cal.','Adapt.','Mis.','KNet','Split','Ens.','IMM-KN']
def finish(f,name):
    for ext in ['png','pdf']:f.savefig(root/'figures'/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.05)
    plt.close(f)
def line(a,x,y,key):
    a.plot(x,y,c=color[key],ls=ls[key],lw=1.45 if key=='ours' else 1.1,label=names[key])
def legend(f,keys,n):
    f.legend(handles=[Line2D([],[],color=color[k],ls=ls.get(k,'none'),marker='.' if k=='y' else None,lw=1.45,label=names[k]) for k in keys],
       ncol=n,loc='upper center',frameon=False,columnspacing=1.25,handlelength=2.6,handletextpad=.5,borderaxespad=0)
def dist(bank):
    cv=bank=='cvct'
    a=scores(bank).groupby(['method','record']).mean(numeric_only=True)
    f,axs=plt.subplots(1,2,figsize=(7.25,2.68));f.subplots_adjust(wspace=.24,bottom=.15,top=.88)
    for ax,dim in zip(axs,'xy'):
        for j,k in enumerate(ids):
            v=a.loc[k]['rmse_'+dim+'_m'].values*(1 if cv else 1000)
            x=np.random.default_rng(2026).uniform(-.29,.29,len(v))+j
            ax.scatter(x,v,s=6,c=color[k],alpha=.65,lw=0)
            ax.boxplot(v,positions=[j],widths=.64,showfliers=False,patch_artist=True,
              boxprops=dict(facecolor=mpl.colors.to_rgba(color[k],.18),edgecolor=color[k],lw=.9),
              medianprops=dict(color='#1d2733',lw=1.1),whiskerprops=dict(color=color[k]),capprops=dict(color=color[k]))
        ax.set_xticks(range(len(ids)),short,fontsize=6.65)
        ax.set_title('('+('a' if dim=='x' else 'b')+') '+dim.upper()+'-axis RMSE')
        ax.grid(axis='x',visible=False)
    axs[0].set_ylabel('Trajectory RMSE ('+('m' if cv else 'mm')+')')
    finish(f,bank+'_distribution')
def example(bank):
    d=dict(np.load(data/(bank+'.npz')));d.update(np.load(data/(bank+'_ens.npz')));cv=bank=='cvct'
    f=plt.figure(figsize=(7.25,4.45))
    gs=f.add_gridspec(2,2,left=.096,right=.98,bottom=.1,top=.842,wspace=.31,hspace=.58,height_ratios=[1.18,1])
    a,z,l,r=[f.add_subplot(g) for g in gs]
    scale=1000 if cv else 1
    T=d['truth'];t=(np.arange(len(T))+2)/(1 if cv else 10)
    sw=np.flatnonzero(np.diff(d['mode']))+1
    focus=sw[0]
    region=slice(max(0,focus-6),focus+7)
    legend(f,['y','truth','IMM_mismatch','knet','ensknets','ours'],3)
    a.scatter(*(d['y']/scale).T,s=3,c=color['y'],lw=0)
    line(a,*(T/scale).T,'truth')
    for key in ['y','truth','IMM_mismatch','knet','ensknets','ours']:
        part=d[key][region]
        if key=='y':z.scatter(*part.T,s=14,fc='none',ec=color['y'],lw=.8)
        else:line(z,*part.T,key)
    z.scatter(*T[focus],marker='D',color='black',s=11,zorder=5)
    a.set_title('(a) Reference path');z.set_title('(b) Detail at '+f'{t[focus]:g} s')
    for ax,unit in [(a,'km' if cv else 'm'),(z,'m')]:
        ax.set(xlabel='X position ('+unit+')',ylabel='Y position ('+unit+')')
        ax.ticklabel_format(useOffset=False)
    x,y=T[focus]/scale
    a.scatter(x,y,s=54,fc='none',ec='#9B5616',lw=1.1,zorder=6)
    a.annotate('Detail', (x,y), xytext=(-40,17),textcoords='offset points',fontsize=7,color='#814417',arrowprops=dict(arrowstyle='-',lw=.65,color='#814417'),bbox=dict(fc='white',ec='none',pad=.6))
    w=100 if cv else 5
    for ax,j in zip([l,r],[0,1]):
        for key in ['IMM_mismatch','knet','ensknets','ours']:
            e=(d[key]-T)[:,j]*(1 if cv else 1000)
            line(ax,t[w-1:],np.sqrt(np.convolve(e**2,np.ones(w)/w,'valid')),key)
        if not cv:
            for ti in t[sw]:ax.axvline(ti,color='#9F703D',ls='--',lw=.55,alpha=.7,zorder=0)
        ax.set(xlim=(t[w-1],t[-1]),ylabel='RMSE ('+('m' if cv else 'mm')+')',xlabel='Time (s)')
        ax.set_title(['(c) X-axis trailing RMSE','(d) Y-axis trailing RMSE'][j])
    finish(f,bank+'_example')
for bank in ['cvct','mujoco']:
    dist(bank);example(bank)
def paired():
    f,axes=plt.subplots(1,2,figsize=(7.25,2.50),sharey=True)
    f.subplots_adjust(left=.197,right=.98,bottom=.22,top=.85,wspace=.12)
    rows=[]
    for j,(ax,bank,mul) in enumerate(zip(axes,['cvct','mujoco'],[1,1000])):
        a=scores(bank).groupby(['method','record']).rmse_position_m.mean()
        ax.axvline(0,color='#465667',lw=.85)
        for i,key in enumerate(ids[:-1]):
            v=(a.loc['ours']-a.loc[key]).values*mul
            lo,hi=np.percentile(np.random.default_rng(17).choice(v,(10000,len(v))).mean(1),[2.5,97.5])
            rows.append([bank,key,len(v),sum(v<0),v.mean()/mul,lo/mul,hi/mul])
            ax.errorbar(v.mean(),5-i,xerr=[[v.mean()-lo],[hi-v.mean()]],color=color[key],fmt='o',ms=4,capsize=3,lw=1.4)
        ax.set_yticks(range(6),[names[key] for key in ids[:-1]][::-1]);ax.set_ylim(-.6,5.6)
        ax.set_title(['(a) CV/CT','(b) Slash MuJoCo'][j])
        ax.set_xlabel('Paired RMSE difference ('+['m','mm'][j]+')')
    pd.DataFrame(rows,columns='bank baseline n wins difference_m lower_m upper_m'.split()).to_csv(data/'paired.csv',index=False)
    finish(f,'paired')
paired()
def stats(bank):
    a=scores(bank).fillna(0)
    return a.groupby(['method','seed']).rmse_position_m.mean().groupby('method').agg(['mean','std'])*(1000 if bank=='mujoco' else 1)
def num(v):
    return f"{v['mean']:.3f}"+(r' $\pm$ '+f"{v['std']:.3f}" if np.isfinite(v['std']) else '')
def tex(name,cap,label,headers,rows,note):
    text=[r'\begin{table}[!htbp]\centering\small',r'\caption{'+cap+r'}\label{tab:'+label+'}',
          r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'c'*(len(headers)-1)+'@{}}',r'\toprule',
          ' & '.join(headers)+r'\\',r'\midrule']
    text+=[' & '.join(row)+r'\\' for row in rows]
    text.extend([r'\bottomrule',r'\end{tabular*}',r'\par\smallskip\parbox{\linewidth}{\footnotesize '+note+'}',r'\end{table}'])
    (root/'tables'/(name+'.tex')).write_text('\n'.join(text)+'\n')
sim=['cvct','mujoco','nclt']
h=[pd.read_csv(data/(b+'_heads.csv')).groupby(['disabled','seed']).rmse_m.mean().groupby('disabled').agg(['mean','std'])*mul for b,mul in zip(sim,[1,1000,1])]
tex('heads','Position RMSE after disabling individual residual outputs at inference.','heads',
    ['Disabled correction','CV/CT (m)','MuJoCo (mm)','NCLT (m)'],
    [[label]+[num(s.loc[k]) for s in h] for k,label in zip(['Pi','Q','R'],[r'Transition logits $\Delta A$',r'Process scale $\delta q$',r'Measurement scale $\delta r$'])]+[['None (full IMM-KN)']+[num(stats(b).loc['ours']) for b in sim]],
    'Weights are frozen. Each row uses the same three training seeds and test observations.')
def nclt():
    banks=sim
    cal=json.loads((data/'scale_calibration.json').read_text())
    def mean(k):
        return np.mean([v['rmse'] for v in cal[k]['dates'].values()])
    np.testing.assert_allclose(mean('Adaptive'),stats('nclt').loc['init','mean'])
    scale_rows=[[r'Adaptive IMM-EKF ($10R_{\rm cal}$)','n/a','n/a',f"{mean('Adaptive_shared'):.3f}"],
                [r'Adaptive IMM-EKF (scaled)','n/a','n/a',f"{mean('Adaptive'):.3f}"]]
    rows=[[names[k]]+['n/a' if b=='nclt' and k=='ensknets' else num(stats(b).loc[k]) for b in banks] for k in ids]
    rows[-1:-1]=scale_rows
    tex('benchmark','Position RMSE on the three test sets.','bench',
        ['Method','CV/CT (m)','MuJoCo (mm)','NCLT (m)'],
        rows,
        r'Learned methods use the best trained weights on validation data (mean $\pm$ sample SD across three seeds). IMM denotes IMM-EKF on NCLT. The two NCLT-only controls use $0.1Q_{\rm nom}$. The scaled control and IMM-KN share $100R_{\rm cal}$. EnsKNets is a task-specific implementation without innovation attention. No matched seven-state NCLT result is available.')
    names['IMM_calibrated']='Calibrated IMM-EKF'
    d=np.load(data/'nclt.npz')
    f,axs=plt.subplots(2,3,figsize=(7.25,3.8))
    f.subplots_adjust(left=.085,right=.98,bottom=.12,top=.835,wspace=.23,hspace=.65)
    legend(f,['IMM_calibrated','init','split','ours'],2)
    rows=[]
    for i,date in enumerate(['2012-11-04','2012-11-16','2013-04-05']):
        a,b=d[f'gap{i}'];mask=d[f'mask{i}']
        t=np.arange(len(mask))+2
        ax=axs[0,i];ax.set_title(date)
        for key in [k for k in ids if k!='ensknets']+['init','low','lowinit']:
            seed=[17,29,41] if key in ('knet','split','ours','low') else [0]
            err=np.array([d[f'{key}{i}_{s}'] for s in seed])
            for s,e in zip(seed,err):
                rms=lambda q:np.sqrt(np.mean(q**2)) if len(q) else np.nan
                rows.append([date,key,s,a+2,b-a,rms(e[mask]),rms(e[a:b]),rms(e[b:b+5]),rms(e[b:b+30])])
            if key not in ('IMM_calibrated','init','split','ours'):continue
            y=err.mean(0)
            for j,x in enumerate(axs[:,i]):
                sl=slice(max(0,a-30),b+30) if j else slice(None)
                line(x,(t-t[a])[sl] if j else t[sl]/60,y[sl],key)
                if j and key=='ours':x.fill_between((t-t[a])[sl],err.min(0)[sl],err.max(0)[sl],color=color[key],alpha=.15)
        for j,x in enumerate(axs[:,i]):
            x.set_ylim(bottom=0);x.margins(x=.01)
            x.axvspan(0 if j else t[a]/60,b-a if j else (b+2)/60,color='#F2CB77',alpha=.36,zorder=0)
            x.set_xlabel('Time from onset (s)' if j else 'Time (min)')
            if j:x.set_title(f'GPS outage: {b-a} s')
            if i==0:x.set_ylabel('Position error (m)')
    pd.DataFrame(rows,columns='date method seed start duration missing longest recovery5 recovery30'.split()).to_csv(data/'outages.csv',index=False)
    finish(f,'gps')
if (data/'nclt.npz').exists():nclt()
