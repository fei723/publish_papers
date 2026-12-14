"""Show matched comparisons. Whiskers are training-seed SD, never date CIs."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(root):
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.55),gridspec_kw={'width_ratios':[1,1.6]})
    def scores(bank,m):
        return np.array([json.loads(f.read_text())['test']['mean']
                         for f in sorted(root.glob(f'{bank}_{m}_*/result.json'))])
    styles=[('cal','Fixed IMM','#64748b','s'),('adaptive','Adaptive IMM','#c84b31','^'),
            ('res','R residual','#0d9488','D'),('full','Full v2.1','#0f4c81','o')]
    for j,(method,label,color,marker) in enumerate(styles):
        for ax,banks in [(a,['cvct']),(b,['speed','corrected','heading','noise','single'])]:
            for i,bank in enumerate(banks):
                v=scores(bank,method)
                assert len(v)==(1 if j<2 else 3)
                y=3-j if ax is a else 4-i+.16*(1.5-j)
                ax.errorbar(v.mean(),y,xerr=v.std(ddof=1) if j>=2 else None,
                            fmt=marker,color=color,markersize=5,capsize=2,lw=1.3,
                            label=label if ax is a else None)
    a.set_yticks(range(4),[s[1] for s in styles[::-1]])
    b.set_yticks(range(5),['Single','Q regimes','Heading','Fit + speed','Raw + speed'])
    a.set_title('(a) CV / CT switching',fontsize=10)
    b.set_title('(b) NCLT motion hypotheses',fontsize=10)
    for ax in [a,b]:
        ax.grid(axis='x',linestyle='--',color='#e5e7eb')
        ax.set_axisbelow(True)
        ax.set_xlabel('Position RMSE / m')
        ax.margins(.12,.13)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.11,1,1))
    for fmt in ['png','pdf']: fig.savefig(root/f'comparison.{fmt}',dpi=300,bbox_inches='tight')

if __name__=='__main__':plot(Path(sys.argv[1]))
