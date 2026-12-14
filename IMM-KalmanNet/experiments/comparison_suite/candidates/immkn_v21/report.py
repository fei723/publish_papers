"""Paired diagnostics on stored predictions, never involved in selection."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .model import dataset,load,BASE


def main(root):
    _,_,_,cv,_=load('cvct',BASE)
    rows={}
    for bank in ['cvct','speed','corrected','heading','single','noise']:
        rows[bank]=dataset(bank)[1][2]
    stats=defaultdict(list)
    records=[]; mode_stats=[]
    for f in sorted(root.glob('*/result.json')):
        obj=json.loads(f.read_text())
        bank,method=obj['bank'],obj['method']
        scores=[]
        with np.load(f.parent/'tracks.npz') as z:
            for i,(key,y,t,bias) in enumerate(rows[bank]):
                assert str(key)==obj['ids'][i]
                error=np.linalg.norm(z[f'p{i}']-t[2:],axis=1)
                mu=z[f'u{i}']
                mode_stats.append([bank,method,obj["seed"],key,*mu.mean(0).tolist(),
                                   *([""] if mu.shape[1]==2 else []),float((mu.max(1)>.95).mean()),
                                   float((mu.argmax(1)==cv[i]["mode"][2:]).mean()) if bank=="cvct" else ""])
                if bank=='cvct':
                    mode=cv[i]['mode']
                    switch=np.r_[False,np.diff(mode)!=0]
                    mask=np.convolve(switch,[1,1,1])[:len(mode)][2:]>0
                else:
                    mask=~np.isfinite(y[2:]).all(1)
                def metric(x):return float(np.sqrt(np.mean(x*x)))
                score=[metric(error),metric(error[mask]),metric(error[~mask]),float(mu.max(1).mean())]
                assert abs(score[0]-obj['test']['per_record'][i])<1e-7
                scores.append(score)
                records.append([bank,method,obj['seed'],key,obj['selected'],*score])
        stats[bank,method].append((obj['selected'],np.mean(scores,axis=0)))
    with (root/"modes.csv").open("w") as handle:
        w=csv.writer(handle)
        w.writerow(["bank","method","seed","record","mean_p0","mean_p1","mean_p2","share_max_p_above_095","cvct_mode_accuracy"])
        w.writerows(mode_stats)
    with (root/'records.csv').open('w') as handle:
        w=csv.writer(handle)
        w.writerow(['bank','method','seed','record','step','rmse','switch3_or_missing','other','mean_max_mu'])
        w.writerows(records)
    text=['# IMM-KN v2.1 探索性实验','',
          '每条轨迹或日期先计算平面位置 RMSE，再等权平均。多种子给出样本标准差。选中步数按种子 17、29、41 排列。0 表示初始模型，传统对照无训练。分段列在 CV/CT 表示切换帧及后两帧，在 NCLT 表示自然 GPS 缺测帧。','',
          '|配置|方法|种子数|选中步数|整体 RMSE|分段 RMSE|其余 RMSE|平均最大模式概率|',
          '|---|---|---:|---|---:|---:|---:|---:|']
    for (bank,method),data in sorted(stats.items()):
        arr=np.array([v for _,v in data])
        steps=','.join(str(j) for j,_ in data) if method not in ('adaptive','cal') else '—'
        std=f' ± {arr[:,0].std(ddof=1):.3f}' if len(data)>1 else ''
        mean,part,other,prob=arr.mean(0)
        text.append(f'|{bank}|{method}|{len(data)}|{steps}|{mean:.3f}{std}|{part:.3f}|{other:.3f}|{prob:.3f}|')
    text+=['','单模型对照使用三个完全一致的传播副本。最大模式概率仅用于诊断分支可分性。测试数据已用于探索，结果不构成独立盲测。']
    (root/'SUMMARY.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text))

if __name__=='__main__':main(Path(sys.argv[1]))
