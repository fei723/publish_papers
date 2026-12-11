"""Restore the author's original CV/CT and RML result views from frozen records.

No filter is rerun and no trajectory is selected by its performance advantage.
Local zooms show the largest mismatch error in the predetermined first case.
"""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
METHODS=['Origin','IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_KN']
OUTPUTS=['final_cvct_trajectory','final_cvct_temporal','final_cvct_distribution','final_rml_example','final_rml_error']
STYLE={'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.8,'pdf.fonttype':42,'savefig.facecolor':'white'}


def trailing_rmse(error,window):
    square=np.asarray(error,float)**2
    sums=np.r_[0.,np.cumsum(square)];end=np.arange(1,len(square)+1);begin=np.maximum(0,end-window)
    return np.sqrt((sums[end]-sums[begin])/(end-begin))


def moving_average(values,window=15):
    half=window//2
    return np.convolve(np.pad(values,(half,half),mode='edge'),np.ones(window)/window,mode='valid')


def generate(runs,output,colors,labels):
    with plt.rc_context(STYLE):
        return _generate(runs,output,colors,labels)


def _generate(runs,output,colors,labels):
    output.mkdir(parents=True,exist_ok=True)
    metadata=dict(source='frozen final evaluation; no new state estimation',initialization_skip=2,
                  cvct_case=70000,rml_vehicle=201,example_training_seed=17,
                  cvct_window_samples=100,cvct_window_policy='trailing; only available post-initialization errors at startup',
                  cvct_distribution='50 independent trajectories; average each axis RMSE across training seeds 17/29/41 within each full-model trajectory',
                  rml_smoothing='centered moving average of Euclidean position error; 15 samples at 30Hz; edge extension; display only',
                  zoom_policy='maximum mismatch error within the predetermined first holdout; no selection across trajectories',sources={})
    def finish(fig,name):
        for ax in fig.axes:
            ax.grid(ls=':',color='0.7',alpha=.6,lw=.6);ax.set_axisbelow(True)
        for ext in ['png','pdf']:fig.savefig(output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    def draw_xy(ax,z,position,lo=0,hi=None,legend=False):
        hi=len(z['truth']) if hi is None else hi
        sl=slice(lo,hi);truth=z['truth'];ax.scatter(z['observation'][sl,0 if position==(0,2) else 1],z['observation'][sl,1 if position==(0,2) else 0],s=3,color='0.72',alpha=.45,label='Measurement')
        xp,yp=position if position==(0,2) else (1,0)
        ax.plot(truth[sl,xp],truth[sl,yp],color='g',lw=1.65,label='Reference')
        for method in METHODS[1:]:
            ax.plot(z[method][sl,xp],z[method][sl,yp],color=colors[method],ls='--' if method=='IMM_calibrated' else '-.' if method=='IMM_adaptive' else '-',lw=1.3 if method=='IMM_KN' else 1.,label=labels[method])
        if legend:ax.legend(fontsize=7.5,framealpha=.9,ncols=2)
    for kind in ['cvct','rml']:
        file=runs/f'final_{kind}_seed17/example.npz';metadata['sources'][str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(runs/'final_cvct_seed17/example.npz') as z:
        truth=z['truth'];time=np.arange(len(truth),dtype=float)
        error=np.linalg.norm(z['IMM_mismatch'][:,[0,2]]-truth[:,[0,2]],axis=1)
        center=int(np.argmax(error[2:])+2);lo=max(2,center-12);hi=min(len(truth),center+13)
        fig,ax=plt.subplots(figsize=(7.4,5.0),layout='constrained');draw_xy(ax,z,(0,2),legend=True)
        ax.set(xlabel='X position / m',ylabel='Y position / m')
        inset=ax.inset_axes([.065,.64,.30,.29]);draw_xy(inset,z,(0,2),lo,hi)
        inset.set_title(f'Local detail: t = {center} s',fontsize=8);inset.tick_params(labelsize=7)
        ax.plot(truth[center,0],truth[center,2],'o',mfc='none',mec='0.25',ms=10,mew=.9)
        ax.indicate_inset_zoom(inset,edgecolor='0.3',lw=.8);finish(fig,'final_cvct_trajectory')
        metadata['cvct_zoom']=dict(center_sample=center,time_s=center,interval_samples=[lo,hi])
        fig,axes=plt.subplots(1,2,figsize=(6.8,3.55),layout='constrained')
        for ax,coordinate,title in zip(axes,[0,2],['X-direction sliding-window RMSE','Y-direction sliding-window RMSE']):
            for method in METHODS:
                e=z[method][2:,coordinate]-truth[2:,coordinate]
                ax.plot(time[2:],trailing_rmse(e,100),color=colors[method],ls='--' if method=='IMM_calibrated' else '-.' if method=='IMM_adaptive' else '-',lw=1.4 if method=='IMM_KN' else 1.15,label=labels[method])
            ax.set(title=title,xlabel='Time / s',ylabel='RMSE / m (100 s window)',xlim=(2,time[-1]))
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='outside upper center',ncols=3,fontsize=9,framealpha=.9)
        finish(fig,'final_cvct_temporal')
    rows=[]
    for seed in [17,29,41]:
        file=runs/f'final_cvct_seed{seed}/evaluation.json'
        metadata['sources'][str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
        rows+=json.loads(file.read_text())['runs']
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.55),layout='constrained');fig.set_constrained_layout_pads(wspace=.14);distribution={}
    for dimension,ax,title in zip(['x','y'],axes,['X-direction trajectory RMSE','Y-direction trajectory RMSE']):
        values=[];distribution[dimension]={}
        for method in METHODS:
            group=[r for r in rows if r['method']==method]
            if any(r['failed'] for r in group):raise ValueError('Failed trials must be reported before drawing this distribution')
            ids=sorted({r['trajectory'] for r in group});assert len(ids)==50
            array=np.array([np.mean([r[f'rmse_{dimension}_m'] for r in group if r['trajectory']==i]) for i in ids]);assert np.all(array>0)
            values.append(array);distribution[dimension][method]=dict(trajectory_ids=ids,axis_rmse_m=array.tolist())
        bp=ax.boxplot(values,patch_artist=True,widths=.5,showfliers=False,tick_labels=['Obs.','Cal.','Adapt.','Mis.','IMM-KN'],medianprops=dict(color='black',lw=1.2))
        for i,(patch,method,array) in enumerate(zip(bp['boxes'],METHODS,values),1):
            patch.set(facecolor=colors[method],alpha=.4,edgecolor='black')
            jitter=np.random.default_rng(7200+i+(100 if dimension=='y' else 0)).uniform(-.13,.13,len(array))
            ax.scatter(i+jitter,array,s=11,c=colors[method],alpha=.55,edgecolors='white',linewidths=.3,zorder=3)
        ax.set(yscale='log',ylabel='Trajectory RMSE / m (log scale)',title=title);ax.tick_params(axis='x',labelsize=9.5)
    finish(fig,'final_cvct_distribution');metadata['cvct_distribution_data']=distribution
    with np.load(runs/'final_rml_seed17/example.npz') as z:
        truth=z['truth'];time=np.arange(len(truth))/30
        error=np.linalg.norm(z['IMM_mismatch'][:,:2]-truth[:,:2],axis=1);center=int(np.argmax(error[2:])+2);lo=max(2,center-30);hi=min(len(truth),center+31)
        fig,axes=plt.subplots(2,1,figsize=(8.4,6.2),layout='constrained')
        draw_xy(axes[0],z,(0,1),legend=True);axes[0].set(title='(a) Full trajectory',ylabel='Lateral position / m')
        axes[0].axvspan(float(truth[lo:hi,1].min()),float(truth[lo:hi,1].max()),color='orange',alpha=.16,lw=0)
        draw_xy(axes[1],z,(0,1),lo,hi);axes[1].set(title=f'(b) Local detail near t = {center/30:.2f} s',xlabel='Longitudinal position / m',ylabel='Lateral position / m')
        finish(fig,'final_rml_example');metadata['rml_zoom']=dict(center_sample=center,time_s=center/30,interval_samples=[lo,hi])
        fig,ax=plt.subplots(figsize=(6.8,3.25),layout='constrained')
        for method in METHODS:
            e=np.linalg.norm(z[method][2:,:2]-truth[2:,:2],axis=1)
            ax.plot(time[2:],e,color=colors[method],lw=.45,alpha=.15)
            ax.plot(time[2:],moving_average(e,15),color=colors[method],lw=1.65 if method=='IMM_KN' else 1.4,ls='--' if method=='IMM_calibrated' else '-.' if method=='IMM_adaptive' else '-',label=labels[method])
        ax.set(xlabel='Time / s',ylabel='Planar position error / m',xlim=(time[2],time[-1]))
        handles,names=ax.get_legend_handles_labels()
        fig.legend(handles,names,loc='outside upper center',fontsize=9,ncols=3,framealpha=.9,title='Bold curves: 0.5 s moving average',title_fontsize=9)
        finish(fig,'final_rml_error')
    (output/'restored_plot_data.json').write_text(json.dumps(metadata,indent=2)+'\n')


def sync(output):
    for directory in ['manuscript_springer','manuscript_zh']:
        target=ROOT.parent.parent/directory/'figures/final';target.mkdir(exist_ok=True,parents=True)
        for name in OUTPUTS:
            for ext in ['png','pdf']:shutil.copy2(output/f'{name}.{ext}',target/f'{name}.{ext}')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=Path,default=ROOT/'artifacts/revision_20261210/runs');parser.add_argument('--output',type=Path,default=ROOT/'reports/final_revision_20261210');parser.add_argument('--sync-manuscripts',action='store_true');args=parser.parse_args()
    from revision.summarize_final import COLORS,LABELS
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.8,'pdf.fonttype':42,'savefig.facecolor':'white'})
    generate(args.runs,args.output,COLORS,LABELS)
    if args.sync_manuscripts:sync(args.output)
    print('Restored views:',', '.join(OUTPUTS))
if __name__=='__main__':main()
