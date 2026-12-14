"""Render only complete seed aggregates. Never treat validation as test data."""
import os,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(os.environ.get('OUT',Path(__file__).resolve().parents[5]/'output/cvct_scale_pilot_20261214'))
def read(p):return json.loads((p/'test.json').read_text())['mean']
names=['KalmanNet','Split-KalmanNet','EnsKNets','AttEnsKNets','IMM-KN']
keys=['knet','split','ensknets','attensknets','immkn']
sizes=[20,500,2000]
if __name__=='__main__':
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.9,3.3),layout='constrained')
    rows=[]
    for i,m in enumerate(['calibrated','adaptive','mismatch']):
        label=['Calibrated IMM','Adaptive IMM','Mismatched IMM'][i]
        v=read(root/('IMM_'+m))
        rows.append([label,'fixed',v,'','','',''])
        ax.axhline(v,color=['#546578','#536747','#935d38'][i],ls=['--',':','-.'][i],lw=1.2,label=label)
    for i,key in enumerate(keys):
        pts=[]
        for n in sizes:
            a=[read(root/f'{n}_{s}_{key}') for s in (17,29,41)]
            pts.append([np.mean(a),np.std(a,ddof=1)])
            rows.append([names[i],n,*pts[-1],*a])
        ax.errorbar(sizes,*np.array(pts).T,marker='o^sDP'[i],color=['#6b7280','#9b569e','#c35529','#008879','#154986'][i],label=names[i],capsize=3,lw=1.8 if i==4 else 1.25)
    ax.set_xscale('log')
    ax.set_xticks(sizes,labels=['20','500','2,000'])
    ax.minorticks_off()
    ax.set(xlabel='Training trajectories',ylabel='Mean position RMSE (m)')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(ls='--',alpha=.25)
    ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
    for ext in ['png','pdf']:fig.savefig(root/('sample_efficiency.'+ext),dpi=300)
    with (root/'summary.csv').open('w') as f:
        csv.writer(f).writerows([['method','size','mean_m','sd_m','seed17','seed29','seed41']]+rows)
