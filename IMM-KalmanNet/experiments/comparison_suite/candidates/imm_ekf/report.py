"""Summarize held-out day and plot longest GPS gap without cherry-picking."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def main(root):
    names=['cv','ct','ctra','imm']
    keys=names+[k+'_avg' for k in names]
    checks=[f'imm{s}_check_{g}' for s in ('','_avg') for g in (.038,.12)]
    result={k:json.loads((root/(k+'.json')).read_text()) for k in keys+checks}
    d=np.load(root/'test.npz')
    missing=~np.isfinite(d['gps']).all(1)
    edges=np.diff(np.r_[0,missing,0])
    a,b=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda ab:ab[1]-ab[0])
    text=['# NCLT 四模型 IMM-EKF 全程实验','',
          '2012-01-08 前 75% 标定，后段验证。2013-04-05 在线连续推理，无重置。按 1 Hz 评价，排除前两个点。位置误差为平面欧氏 RMSE（m）。每组 18 个参数组合，按验证段全程 RMSE 选取。avg 表示上一 200 ms 的角速度均值。','',
          '|方法|全程|转弯|GPS 缺测|最长缺测|航向 RMSE (°)|转弯精确率|召回率|','|---|---|---|---|---|---|---|---|']
    errs={}
    for key in keys+checks:
        r=result[key]
        z=np.load(root/(key+'_track.npz'))
        e=np.linalg.norm(d['truth']-z['x'][::5,:2],axis=1)
        np.testing.assert_allclose(np.mean(e[2:]**2)**.5,r['rmse'])
        np.testing.assert_allclose(z['u'].sum(1),1.)
        errs[key]=e
        if key==checks[0]:text.append('|**固定参数诊断**||||||||')
        pr=f"{r['ct_precision']:.1%}|{r['ct_recall']:.1%}" if 'ct_precision' in r else '—|—'
        text.append(f"|{key}|{r['rmse']:.3f}|{r['turn']:.3f}|{r['missing']:.3f}|{np.mean(e[a:b]**2)**.5:.3f}|{r['yaw_deg']:.2f}|{pr}|")
    z=np.load(root/'imm_avg_track.npz')
    p=z['u'][::5][2:]
    turn=z['turn'];pred=p.argmax(1)==3
    tp=int(sum(turn&pred))
    text+=['',f'参考位置每秒位移至少 0.1 m 且参考航向变化至少 10° 视为转弯，共 {turn.sum()} 个采样点。CT 后验最大时记为转弯，区间均值方案命中 {tp}，误报 {sum(pred)-tp}，漏报 {sum(turn)-tp}。以上为逐秒工况代理指标。', '',
           f'最长 GPS 缺测为 [{a}, {b}) s。固定参数诊断锁定位置过程噪声标准差 0.035 m，航向观测标准差 0.35 rad，方法名后缀为陀螺观测标准差（rad/s）。该诊断单列，不参与选模。','',
           '只有一个测试日，且已在前期试验中查看过。各模型结构和转换概率为人工设定。MS25 航向和角速度可能存在相关误差，本轮按对角观测协方差处理。没有训练神经网络。']
    (root/'SUMMARY.md').write_text('\n'.join(text)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
                        'axes.spines.right':False,'axes.spines.top':False})
    fig,axes=plt.subplots(3,1,figsize=(9,6.1),layout='constrained')
    t=np.arange(len(missing))
    h=axes[0]
    for left,right in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if right-left>2:h.axvspan(left,right,color='#fce6b7',lw=0)
    for key,col in [('ctra_avg','#c54930'),('imm_avg','#174f83')]:
        h.plot(t[2:],errs[key][2:],color=col,lw=1.1,label='CTRA-EKF' if key.startswith('ctra') else 'IMM-EKF')
    h.set(xlim=(0,t[-1]),ylabel='Position error / m',ylim=(0,55))
    h.legend(ncol=2,frameon=False,loc='upper right')
    h.set_title('(a) Full test day   |   GPS gaps longer than 2 s shaded',loc='left',fontsize=10)
    for ax in axes[1:]:
        ax.set_xlim(a-30,b+30)
        ax.axvline(a,color='#b47e21',ls='--');ax.axvline(b,color='#b47e21',ls='--')
    h=axes[1]
    yaw=np.rad2deg(np.angle(np.exp(1j*np.diff(d['ref']))))
    h.plot(t[1:],yaw,color='#34495e',lw=1.1)
    h.set_ylabel('Yaw change / °')
    h.set_title(f'(b) Reference yaw change per second   |   Longest GPS gap from {a} to {b} s',loc='left',fontsize=10)
    h=axes[2]
    h.fill_between(t[2:],0,turn.astype(float),step='mid',color='#efba61',alpha=.6,label='Reference turn')
    h.plot(t[2:],p[:,3],color='#0f4c81',lw=1.2,label='CT probability')
    h.set(ylim=(0,1.36),yticks=[0,.5,1],ylabel='Probability',xlabel='Time / s')
    h.legend(frameon=False,ncol=2,loc='upper left')
    h.set_title('(c) Coordinated-turn posterior and reference intervals',loc='left',fontsize=10)
    for ax in axes:ax.grid(axis='y',ls='--',alpha=.25)
    for ext in ('png','pdf'):fig.savefig(root/f'overview.{ext}',dpi=300,bbox_inches='tight')

if __name__=='__main__':main(Path(sys.argv[1]))
