"""Compare seed results and independently recompute test errors from traces."""
import sys,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .filter import wrap

names={'base':'IMM-EKF','gyro':'Gyro R','gps':'GPS R','both':'Both R','pi':'Transition','full':'Joint'}
def metrics(data,track):
    x,u=track['x'],track['u']
    assert np.isfinite(x).all() and (u>=0).all()
    np.testing.assert_allclose(u.sum(1),1.,atol=1e-12)
    e=np.linalg.norm(x[10::5,:2]-data['truth'][2:],axis=-1)
    moving=np.linalg.norm(np.diff(data['truth'],axis=0),axis=1)[1:]>=.1
    turn=(abs(wrap(np.diff(data['ref'])))[1:]>=np.deg2rad(10))&moving
    miss=~np.isfinite(data['gps'][2:]).all(1)
    edges=np.diff(np.r_[0,miss,0])
    a,b=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda z:z[1]-z[0])
    ct=u[10::5].argmax(1)==3
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    return dict(rmse=rms(e),turn=rms(e[turn]),missing=rms(e[miss]),long_gap=rms(e[a:b]),
                precision=float(turn[ct].mean()) if ct.any() else 0.,recall=float(ct[turn].mean()),
                yaw=rms(np.rad2deg(wrap(x[10::5,3]-data['ref'][2:]))),peak=float(e.max()))

def report(src,root):
    data=np.load(src/'test.npz')
    baseline=metrics(data,np.load(src/'imm_avg_track.npz'))
    records=[dict(variant='base',seed=0,step=0,**baseline)]
    lines=['# 七维神经 IMM-EKF 对照','',
           '2012-01-08 前 75% 训练，后段验证。2013-04-05 单日全程测试。5 Hz 在线估计，1 Hz 评分。位置指标为二维 RMSE（m），航向为 RMSE（度）。分支名称表示学习的变量。','',
           '|配置|选中步数|全程|转弯|GPS 缺测|最长缺测|航向|CT 精确率|CT 召回率|',
           '|---|---|---|---|---|---|---|---|---|']
    groups={}
    for tag in names:
        if tag!='base':
            for seed in [17,29,41]:
                folder=root/f'{tag}_{seed}'
                result=json.loads((folder/'result.json').read_text())
                hist=json.loads((folder/'history.json').read_text())
                assert min(hist,key=lambda z:z['validation']['rmse'])['step']==result['selected']
                vals=metrics(data,np.load(folder/'track.npz'))
                for key,v in vals.items():np.testing.assert_allclose(v,result['test'][key])
                records.append(dict(variant=tag,seed=seed,step=result['selected'],**vals))
        group=[row for row in records if row['variant']==tag]
        groups[tag]=group
        steps=','.join(str(r['step']) for r in group) if tag!='base' else '—'
        def stat(k):
            vals=np.array([r[k] for r in group])
            if k in ['precision','recall']:return f'{vals.mean():.1%}'
            return f'{vals.mean():.3f}'+(f' ± {vals.std(ddof=1):.3f}' if k=='rmse' and tag!='base' else '')
        lines.append('|'+names[tag]+'|'+steps+'|'+'|'.join(stat(k) for k in
               ['rmse','turn','missing','long_gap','yaw','precision','recall'])+'|')
    lines+=['','步数按 17、29、41 排列。0 表示恢复解析基线，三种子标准差仅反映训练波动。CT 真值代理要求每秒位移至少 0.1 m 且参考航向变化至少 10°。最长缺测为 [2143, 2417) s。','',
            '每个变体仅按验证位置 RMSE 选择检查点。解析先验固定为之前的 200 ms 角速度均值配置。未增加模式标签监督，未使用未来 GPS 信息。测试日期已在探索过程中查看，不能作为独立盲测。']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    with (root/'metrics.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout='constrained',sharey=True)
    for ax,key,title in zip(axes,['rmse','missing','turn'],['Full route','Missing GPS','Turns']):
        ax.axvline(baseline[key],color='#bd5034',ls='--',lw=1)
        for i,tag in enumerate(names):
            vals=[r[key] for r in groups[tag]]
            y=5-i
            ax.scatter(vals,y+np.linspace(-.12,.12,len(vals))*(len(vals)>1),s=15,color='#9caeba')
            ax.scatter(np.mean(vals),y,marker='D',s=27,color='#0f4c81' if i else '#bd5034',zorder=4)
        ax.set_title(title,fontsize=10)
        ax.set_yticks(range(6),list(names.values())[::-1])
        ax.set_xlabel('Position RMSE / m')
        ax.grid(axis='x',ls='--',alpha=.3)
        ax.margins(.12,.1)
    fig.supxlabel('Grey dots: training seeds     Diamonds: mean     Dashed line: analytical IMM-EKF',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(root/f'comparison.{ext}',dpi=300,bbox_inches='tight')
    print('\n'.join(lines))

if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
