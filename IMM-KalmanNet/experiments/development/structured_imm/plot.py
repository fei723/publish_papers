"""Plot incremental development losses; all validation curves use first600 frames."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exp1'))
from plot_training import style,grid


def render(run):
    run=Path(run);style();fig,axes=plt.subplots(3,2,figsize=(10.4,8.7),constrained_layout=True)
    colors=['#0F4C81','#0D9488','#C84B31'];names={'joint':'联合学习 Π 与 Q/R','noise':'仅学习 Q/R','transition':'仅学习转移先验 Π'}
    for row,method in enumerate(['joint','noise','transition']):
        for seed,color in zip([17,29,41],colors):
            p=run/f'{method}_seed{seed}/training.json'
            if not p.exists():continue
            d=json.loads(p.read_text());h=d['history'];loss=[v for v in h if v['loss'] is not None]
            if loss:axes[row,0].plot([v['step'] for v in loss],[v['loss'] for v in loss],color=color,linewidth=1.5,marker='.',label=f'Seed {seed}')
            val=[v for v in h if v['validation_rmse_m'] is not None]
            axes[row,1].plot([v['step'] for v in val],[v['validation_rmse_m'] for v in val],color=color,linewidth=1.5,marker='.',label=f'Seed {seed}')
            if val:
                axes[row,1].axhline(val[0]['validation_rmse_m'],color='#9CA3AF',linestyle='--',linewidth=.7)
                best=next(v for v in val if v['step']==d['best_step'])
                axes[row,1].scatter(best['step'],best['validation_rmse_m'],marker='*',s=70,color=color,zorder=4)
        axes[row,0].set_title(names[method]+'：训练损失');axes[row,1].set_title(names[method]+'：验证误差')
        axes[row,0].set_ylabel('训练目标（区间均值）');axes[row,1].set_ylabel('位置 RMSE / m')
        for ax in axes[row]:
            grid(ax);ax.set_xlabel('参数更新次数')
            if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False)
    fig.suptitle('结构化 IMM-KN 开发训练 · 不代表测试排名\n训练：状态误差＋预测 NLL＋调制正则；验证：同一 8 条轨迹前 600 帧',fontsize=10.5)
    out=run/'plots';out.mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        tmp=out/f'.training_curves.tmp.{ext}';fig.savefig(tmp,dpi=300,bbox_inches='tight');tmp.replace(out/f'training_curves.{ext}')
    plt.close(fig)


if __name__=='__main__':
    render(sys.argv[1])
