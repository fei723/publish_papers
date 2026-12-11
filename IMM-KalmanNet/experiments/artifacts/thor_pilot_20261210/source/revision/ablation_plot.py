"""Half-violin + box + trajectory points, following the author's MATLAB-style plot.

Visual reference: Time_attention_LSTM_KF/script/KF_LSTM_UKF_Fuse_circle_test.py,
plot_rmse_comparison_violin_matlab_style_corrected(). Only the presentation is
adapted: each sample remains an independent trajectory's relative RMSE.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


def half_violin_box_points(ax, samples, position, color, seed):
    values=np.asarray(samples,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a finite, nonempty trajectory-level sample array')
    center=position+.025
    # Draw the density only over observed support; do not invent negative ratios
    # or clip high-error trajectories. KDE bandwidth uses the standard Scott rule.
    if len(values)>1 and np.ptp(values)>np.finfo(float).eps*max(1.,np.max(abs(values))):
        y=np.linspace(values.min(),values.max(),240)
        density=gaussian_kde(values,bw_method='scott')(y)
        width=density/density.max()*.32
        ax.fill_betweenx(y,center,center+width,facecolor=color,alpha=.24,zorder=2)
        ax.plot(center+width,y,color=color,lw=.85,alpha=.8,zorder=3)
    ax.boxplot([values],positions=[position-.12],widths=.16,patch_artist=True,
               showfliers=False,manage_ticks=False,
               boxprops=dict(facecolor=color,alpha=.45,edgecolor='black',linewidth=.7),
               medianprops=dict(color='black',linewidth=1.25),
               whiskerprops=dict(color='black',linewidth=.7),
               capprops=dict(color='black',linewidth=.7))
    jitter=np.random.default_rng(seed).uniform(-.055,.055,len(values))
    # Every sample is shown, including points beyond Tukey boxplot whiskers.
    ax.scatter(position+.10+jitter,values,s=12,c=color,alpha=.72,
               edgecolors='white',linewidths=.3,zorder=5)


def ablation_figure(groups,colors,titles):
    """groups: ordered list of datasets, each containing four method arrays."""
    fig,axes=plt.subplots(1,len(groups),figsize=(7.4,3.05),layout='constrained')
    axes=np.atleast_1d(axes)
    for dataset_index,(ax,data,title) in enumerate(zip(axes,groups,titles)):
        for method_index,(samples,color) in enumerate(zip(data,colors)):
            half_violin_box_points(ax,samples,method_index+1,color,1700+10*dataset_index+method_index)
        values=np.concatenate(data);lo=min(float(values.min()),1.);hi=max(float(values.max()),1.)
        pad=max((hi-lo)*.09,.04)
        ax.set_ylim(max(0.,lo-pad),hi+pad)
        ax.set_xlim(.55,4.55);ax.set_xticks([1,2,3,4],['Mix','Cov','Frame','Full'])
        ax.set_title(title,fontsize=10.5,pad=8)
        ax.set_ylabel('RMSE / calibrated IMM',fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        ax.axhline(1.,color='0.35',ls='--',lw=.85,zorder=1)
        ax.grid(axis='y',color='0.7',ls=':',lw=.6,alpha=.6);ax.set_axisbelow(True)
    return fig
