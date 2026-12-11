"""Incremental original-style learning curves; never modifies manuscript figures."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'development/exp1'))
from plot_training import style,grid


def main():
    root=Path(sys.argv[1]);style();fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for name,color in [('plain','#0F4C81'),('attention','#C84B31')]:
        p=root/name/'training.json'
        if not p.exists():continue
        rows=json.loads(p.read_text())['history'];tr=[r for r in rows if r['loss'] is not None]
        if tr:axes[0].plot([r['epoch'] for r in tr],[r['loss'] for r in tr],color=color,label=name+' train')
        axes[0].plot([r['epoch'] for r in rows],[r['validation_loss'] for r in rows],color=color,linestyle='--',label=name+' validation')
        axes[1].plot([r['epoch'] for r in rows],[r['position_rmse_m'] for r in rows],color=color,label=name)
    axes[0].set_ylabel('Normalized multitask loss');axes[1].set_ylabel('Validation position RMSE / m')
    for ax in axes:
        grid(ax);ax.set_xlabel('Epoch')
        if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False)
    fig.suptitle('EnsKNets / AttEnsKNets independent reimplementation · regenerated data',fontsize=10)
    out=root/'plots';out.mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        tmp=out/f'.curves.tmp.{ext}';fig.savefig(tmp,dpi=300,bbox_inches='tight');tmp.replace(out/f'curves.{ext}')
    plt.close(fig)


if __name__=='__main__':main()
