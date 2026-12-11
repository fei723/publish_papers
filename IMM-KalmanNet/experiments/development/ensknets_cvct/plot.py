"""Incremental expert and fusion loss/validation curves."""
import json,sys
from common import RUN,HERE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(HERE.parent/'exp1'))
from plot_training import style,grid


def main():
 style();fig,axes=plt.subplots(3,2,figsize=(10,8.5),constrained_layout=True)
 for row,label in enumerate(['expert0','expert1','fusion']):
  for seed,color in zip([17,29,41],['#0F4C81','#0D9488','#C84B31']):
   p=RUN/f'seed{seed}'/'training.json' if label=='fusion' else RUN/f'seed{seed}'/label/'training.json'
   if not p.exists():continue
   h=json.loads(p.read_text())['history'];tr=[v for v in h if v['loss'] is not None]
   if tr:axes[row,0].plot([r['step'] for r in tr],[r['loss'] for r in tr],color=color,label=str(seed))
   axes[row,1].plot([r['step'] for r in h],[r['validation_rmse_m'] for r in h],color=color,label=str(seed))
  axes[row,0].set_title(label+' train loss');axes[row,1].set_title(label+' validation RMSE')
  axes[row,0].set_ylabel('Loss');axes[row,1].set_ylabel('Position RMSE / m')
  for ax in axes[row]:
   ax.set_xlabel('Update');grid(ax)
   if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False)
 fig.suptitle('EnsKNets CV/CT two-model adaptation · same train20 / validation8 observations',fontsize=10.5)
 out=RUN/'plots';out.mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(out/f'training.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)


if __name__=='__main__':main()
