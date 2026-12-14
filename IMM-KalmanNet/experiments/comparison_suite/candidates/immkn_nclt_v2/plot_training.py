"""Draw recorded distillation/finetune loss; never rerun training."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    logs=json.loads((a.output/'distill_log.json').read_text());ft=json.loads((a.output/'finetune_log.json').read_text())
    fig,ax=plt.subplots(1,3,figsize=(12,3.3),layout='constrained')
    for k,r in logs.items():
        h=r['history'];ax[0].plot([v['step'] for v in h],[v['validation_mse'] for v in h],label=k,lw=1.2)
    ax[0].set_yscale('log');ax[0].set_ylabel('Normalized teacher validation MSE');ax[0].set_xlabel('Updates per head');ax[0].legend(ncol=2,fontsize=7,frameon=False)
    train=[v for v in ft if 'train_loss' in v]
    ax[1].plot([v['step'] for v in train],[v['train_loss'] for v in train],color='#C84B31',marker='o',ms=3)
    ax[1].set_ylabel('Normalized position loss (sampled batches)');ax[1].set_xlabel('Finetune update')
    ax[2].plot([v['step'] for v in ft],[v['validation_rmse_m'] for v in ft],color='#0F4C81',marker='o',ms=3)
    ax[2].set_ylabel('Validation position RMSE / m');ax[2].set_xlabel('Finetune update')
    for axis in ax:axis.grid(ls='--',color='#E5E7EB');axis.set_axisbelow(True)
    for ext in ('png','pdf'):fig.savefig(a.output/f'nclt_training.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
