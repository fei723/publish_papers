"""Post-hoc validation error attribution. Reference positions are never policy inputs."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from candidates.nclt27.controls import setup,tr
from .long_train import SEEDS

def main(data,root):
    setup(data)
    folder=root/'nclt'
    info={}
    fig,axes=plt.subplots(2,1,figsize=(8.3,4.7),layout='constrained')
    for ax,d in zip(axes,tr.splits['validation']):
        m,g,t,h=tr.load(d)[0]
        gps_error=np.linalg.norm(g[2:]-t[2:],axis=-1)
        def errors(seed,variant):
            with np.load(folder/f'audit_{d}_{seed}_{variant}.npz') as obj:return obj['errors']
        base=errors(0,'initial')
        trained=np.stack([errors(s,'full') for s in SEEDS])
        no_r=np.stack([errors(s,'no_R') for s in SEEDS])
        excess=(trained**2).mean(0)-base**2
        index=int(np.convolve(excess,np.ones(60),'valid').argmax())
        span=slice(index,index+60)
        mask=gps_error>20
        share=lambda sel:float(excess[sel].sum()/excess.sum()) if abs(excess.sum())>1e-8 else None
        info[d]=dict(seconds=len(base),observed=int(np.isfinite(gps_error).sum()),
                     peak_gps_error_m=float(np.nanmax(gps_error)),over20_count=int(mask.sum()),
                     over20_net_excess_fraction=share(mask),start_s=index+2,end_exclusive_s=index+62,
                     worst_minute_net_excess_fraction=share(span),
                     window_initial=float(np.sqrt(np.mean(base[span]**2))),
                     window_network=float(np.sqrt(np.mean(trained[:,span]**2))),
                     window_no_R=float(np.sqrt(np.mean(no_r[:,span]**2))))
        sec=np.arange(len(base))+2
        local=(sec>=index+2-100)&(sec<index+62+100)
        ax.axvspan(index+2,index+62,color='#FEF3C7',alpha=.7,zorder=0)
        ax.plot(sec[local],gps_error[local],'o',ms=2.2,color='#9CA3AF',label='GPS vs reference')
        ax.plot(sec[local],base[local],lw=1.6,color='#0F4C81',label='Adaptive IMM-EKF')
        ax.plot(sec[local],trained.mean(0)[local],lw=1.25,color='#C84B31',label='v3, step 100')
        ax.plot(sec[local],no_r.mean(0)[local],lw=1.3,ls='--',color='#0D9488',label='v3, R correction off')
        ax.set_ylabel('Position error (m)')
        ax.set_title(d,fontsize=10,loc='left')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',ls='--',alpha=.3)
        ax.set_axisbelow(True)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.36),ncol=4,frameon=False,fontsize=8.5)
    axes[-1].set_xlabel('Elapsed time (s)')
    for ext in ['pdf','png']:fig.savefig(root/('validation_windows.'+ext),bbox_inches='tight',dpi=300)
    (root/'validation_windows.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
