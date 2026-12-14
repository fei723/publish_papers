"""Aggregate only complete seed sets. Keep instability visible."""
import csv,json,sys
from pathlib import Path
import numpy as np

def report(root):
    text=['# IMM-KN v2.1 长序列验证','',
          '各记录等权位置 RMSE（m），均值 ± 三种子样本标准差。分段指 CV/CT 切换起三帧或 NCLT 自然缺测期。第 0 步为仅蒸馏。','',
          '|输入|方法|通过|选中步数|整体|分段|模式准确率|平均最大概率|',
          '|---|---|---|---|---|---|---|---|']
    labels=dict(knet='KalmanNet',scaled='Split，尺度归一化',warm='Split，解析初始化',split='Split，随机初始化',
                v2='v2',plain='v2.1',kl='v2.1 + KL')
    def fmt(v):
        return f'{np.mean(v):.3f} ± {np.std(v,ddof=1):.3f}'
    for bank in ['cvct','corrected']:
        for method,name in labels.items():
            if bank=='corrected' and method not in ('plain','kl'):continue
            fs=sorted(root.glob(f'{bank}_{method}_*/results.json'))
            runs=[json.loads(f.read_text()) for f in fs]
            head=f'|{bank}|{name}|{len(runs)}/3|'
            if len(runs)!=3:
                text.append(head+'—|未齐或发散|—|—|—|')
                continue
            assert all([a['id'] for a in z['records']]==[a['id'] for a in runs[0]['records']] for z in runs)
            def metric(key):
                if key not in runs[0]['records'][0]:return '—'
                return fmt([np.mean([r[key] for r in z['records']]) for z in runs])
            text.append(head+','.join(str(z['selected']) for z in runs)+'|'+
                        '|'.join(metric(k) for k in ['rmse','segment','accuracy','confidence'])+'|')
    text+=['','corrected 沿用原 22/2/3 日期和训练集位移标定。与下面两个原始传感器包的结果分开阅读。','',
           '## 高频原始 NCLT 录制','',
           '2012-01-08 全日标定，2013-04-05 测试。三工况由轮速、角速度阈值定义。离线 RTS 使用未来观测。','',
           '|配置|在线|在线缺测段|离线|离线缺测段|','|---|---|---|---|---|']
    raw=root/'raw'
    metrics=json.loads((raw/'raw.json').read_text())['2013-04-05']
    for k,v in metrics.items():
        if isinstance(v,dict):
            text.append(f'|{k}|'+ '|'.join(f'{v[j]:.3f}' if j in v else '—' for j in ['online','online_missing','offline','offline_missing'])+'|')
    text+=['','### 神经残差配对试验','',
           '2012-01-08 前 75% 标定并训练，后 25% 验证。采用相同两帧起点、解析鲁棒规则和运动先验，测试 2013-04-05 全程。第 0 步对应解析 IMM。','',
           '|方法|选中步数|在线|缺测段|平均最大概率|','|---|---|---|---|---|']
    for tag,source,name in [('plain','initial','解析鲁棒 IMM'),('plain','test','v2.1'),('kl','test','v2.1 + KL'),('fixedq','test','固定 Q 重训'),('fixedqkl','test','固定 Q + KL 重训')]:
        results=[json.loads(p.read_text()) for p in sorted(raw.glob(f'raw_{tag}_*/results.json'))]
        if len(results)!=3:continue
        vals=[r[source] for r in results]
        chosen=','.join(str(r['selected']) for r in results) if source=='test' else '—'
        text.append(f'|{name}|{chosen}|'+ '|'.join(fmt([r[k] for r in vals]) for k in ['mean','missing','confidence'])+'|')
    text+=['','### 固定检查点的事后诊断','','只更改推理分支，不重选权重。此诊断启发了固定 Q 的重训，不能当成独立验证。','',
           '|配置|干预|整体|缺测段|最长缺测段|','|---|---|---|---|---|']
    for tag in ['plain','kl']:
        paths=sorted(raw.glob(f'raw_{tag}_*/diagnostic.csv'))
        if len(paths)!=3:continue
        stats={}
        for path in paths:
            with path.open() as f:
                for row in csv.DictReader(f):
                    stats.setdefault(row['intervention'],[]).append([float(row[k]) for k in ['rmse','missing','longest']])
        for key,vals in stats.items():
            text.append(f'|{tag}|{key}|'+ '|'.join(fmt(v) for v in np.array(vals).T)+'|')
    text+=['','[固定滞后数据](raw/lag.csv) · [原始数据分析](raw/raw.json) · [轨迹图](raw/raw_comparison.pdf)','',
           '探索性结果。旧 v2 复用内部量蒸馏检查点，其他 CV/CT 学习模型各做 100 步解析 IMM 位置蒸馏。微调 1000 步。Split 改动初始化的结果单列。原始包与旧数据日期重叠，不构成新盲测。']
    (root/'SUMMARY.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text))
if __name__=='__main__':report(Path(sys.argv[1]))
