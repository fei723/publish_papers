"""Recheck the same windows chosen on validation step 100. Do not reselect windows."""
import json,sys,csv
from pathlib import Path
import numpy as np
from .long_train import SEEDS

def confirm(root):
    info=json.loads((root/'validation_windows.json').read_text())
    lines=['# 观测噪声修正的验证日复核','',
           '根据第 100 步相对解析初值增加的平方误差总和，在每个验证日选择最大连续 60 秒区间。后续保持起止时间不变。只用于误差定位，未用于模型选择。整日数字按种子等权平均，区间 RMSE 合并三种子的逐秒平方误差后开方。','',
           '|日期|训练步|整日 v3|整日关闭 R 修正|区间 s|区间解析初值|区间 v3|区间关闭 R 修正|',
           '|---|---|---|---|---|---|---|---|']
    for day,win in info.items():
        lo,hi=win['start_s'],win['end_exclusive_s']
        for step in [100,200,300]:
            suffix='' if step==100 else f'_{step}'
            def rmse(mask,local):
                seeds=[0] if mask=='initial' else SEEDS
                e=[]
                for seed in seeds:
                    with np.load(root/'nclt'/f'audit{suffix}_{day}_{seed}_{mask}.npz') as f:e.append(f['errors'])
                a=np.stack(e)
                return np.sqrt(np.mean(a[:,lo-2:hi-2]**2)) if local else np.sqrt(np.mean(a**2,axis=1)).mean()
            rows=[f'{rmse(k,False):.3f}' for k in ('full','no_R')]+[f'{lo}–{hi}']+[f'{rmse(k,True):.3f}' for k in ('initial','full','no_R')]
            lines.append('|'+ '|'.join([day,str(step),*rows])+'|')
    text='\n'.join(lines)+'\n'
    (root/'validation_audit.md').write_text(text)
    print(text)
if __name__=='__main__':confirm(Path(sys.argv[1]))
