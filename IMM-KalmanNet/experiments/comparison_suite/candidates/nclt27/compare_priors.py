"""Summarize the one-step extension and sensitivity to validation dates."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    dest=root/'p0_refined'
    read=lambda p:json.loads(p.read_text())
    a=read(root/'p0/results.json')
    b=read(dest/'results.json')
    grid=read(dest/'grid.json')
    splits=read(dest/'protocol.json')['splits']
    names=['EKF','IMM','Adaptive']
    lines=['# NCLT 先验标定与边界复核','',
      '沿用原转移矩阵，仅扩展 Q 与 GPS R 的协方差倍率。初始位置协方差保持不变。按两个验证日位置 RMSE 的等权平均选参，所有日期独立连续递推。特定日期已在早期探索中查看，结果仅用于开发。','',
      '|模型|配置|Q|GPS R|验证 m|测试 m|转弯 m|缺测 m|最长缺测 m|航向 °|',
      '|---|---|---|---|---|---|---|---|---|---|']
    rows={}
    for m in names:
        rows[m]=[a[m+'_original'],a[m+'_joint'],b[m]]
        for tag,v in zip(['原版','首轮','扩展'],rows[m]):
            q,r=v['key'][1:3]
            lines.append(f'|{m}|{tag}|{q:g}|{r:g}|'+ '|'.join(f'{x:.3f}' for x in [v['validation'],*[v['mean'][k] for k in ['rmse','turn','missing','long_gap','yaw']]])+'|')
    lines+=['','|扩展选参|'+'|'.join(splits['test'])+'|','|---|---|---|---|']
    for m,v in b.items():lines.append('|'+m+'|'+'|'.join(f"{v['dates'][d]['rmse']:.3f}" for d in splits['test'])+'|')
    lines+=['','Adaptive_shared 表示采用固定 IMM 选出的参数进行在线自适应。','',
            '|模型|单日验证|Q|R|当日 RMSE / m|','|---|---|---|---|---|']
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.35),layout='constrained',sharey=True)
    for m,ax in zip(names,axes):
        sub=[v for v in grid if v['key'][0]==m]
        for d in splits['validation']:
            z=min(sub,key=lambda v:v['dates'][d]['rmse'])
            lines.append(f"|{m}|{d}|{z['key'][1]:g}|{z['key'][2]:g}|{z['dates'][d]['rmse']:.3f}|")
        for j,(v,label,col) in enumerate(zip(rows[m],['Original','Grid 1','Extended'],['#9CA3AF','#0D9488','#0F4C81'])):
            ax.bar(np.arange(3)+(j-1)*.26,[v['dates'][d]['rmse'] for d in splits['test']],width=.25,label=label,color=col)
        ax.set_xticks(range(3),[d[2:].replace('-','/') for d in splits['test']],fontsize=8)
        ax.set_title({'EKF':'CTRA-EKF','IMM':'IMM-EKF','Adaptive':'Adaptive IMM-EKF'}[m],fontsize=10)
        ax.spines[['right','top']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.3,ls='--')
    axes[0].set_ylabel('Position RMSE (m)')
    axes[-1].legend(fontsize=8,frameon=False)
    for ext in ['pdf','png']:fig.savefig(dest/('comparison.'+ext),dpi=300,bbox_inches='tight')
    text='\n'.join(lines)+'\n'
    (dest/'summary.md').write_text(text)
    print(text)
if __name__=='__main__':main(Path(sys.argv[1]))
