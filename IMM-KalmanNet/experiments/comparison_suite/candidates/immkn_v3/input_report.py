"""Standalone status and validation-only summary. Never load test scores."""
from pathlib import Path
import json,csv,time,sys
from statistics import mean

def render(root):
    lines=['# IMM-KN v3 输入消融 · seed 17','','验证集位置 RMSE（m），同一组使用相同的前 300 步样本。保留解析初值作为选模候选。各项遮蔽发生在 GRU 输入端。','']
    rows=[]
    for bank in ('cvct','nclt'):
        d=root/bank
        conf=json.loads((d/'protocol.json').read_text())
        tags=conf['variants']
        log=(root/(bank+'.log')).read_text()
        steps={t:0 for t in tags}
        for line in log.splitlines():
            if line.startswith('train '):
                _,tag,k,*_=line.split()
                steps[tag]=int(k)
        old=root.parent/'immkn_v3_uniform256'/bank
        if bank=='cvct':old=old/'17'
        ref=json.loads((old/'validation.json').read_text())['scores']['17'] if (old/'validation.json').exists() else {}
        done=(d/'done').exists()
        lines+=['## '+bank.upper()+' · '+('完成' if done else f'训练 {min(steps.values()) if bank=="cvct" else steps[tags[0]]}/300 步，验证异步执行'),'',
           '|变体|0 步|100 步|200 步|300 步|含初值最优步|','|---|---:|---:|---:|---:|---:|']
        diffs=[]
        for tag in tags:
            cells=[]; scores={}
            for k in (0,100,200,300):
                path=d/(tag if k else tags[0])/f'{k}.json'
                if not path.exists():
                    cells.append('—');continue
                m=json.loads(path.read_text());v=m['rmse']; scores[k]=v
                if tag==tags[0] and str(k) in ref:diffs.append(abs(v-ref[str(k)]['mean']['rmse']))
                cells.append(f'{v:.5f}')
                row=dict(dataset=bank,variant=tag,step=k,rmse=v)
                for key in ('turn','missing','long_gap'):
                    vals=[x[key] for x in m['records'].values() if x.get(key)!=None]
                    row[key]=mean(vals) if vals else ''
                rows.append(row)
            best=str(min(scores,key=scores.get)) if len(scores)==4 else '待完成'
            lines.append('|'+tag+'|'+'|'.join(cells)+'|'+best+'|')
        if diffs:lines+=['',f'完整模型与历史同一步数的最大验证误差差值为 {max(diffs):.4g} m。','']
    lines+=['','A7 在 F3 原时间尺度上按当前预测概率加权后保留四维，其他 F3 通道补零。B0 只保留 F2 与有效标志，B1 增加 F1。CV/CT 无缺测，A6 仅移除恒定间隔输入。单种子短程结果只用于筛选。']
    for name in ['summary.md','scores.csv']:
        tmp=root/(name+'.tmp')
        if name.endswith('.md'):tmp.write_text('\n'.join(lines)+'\n')
        else:
            with tmp.open('w') as f:
                w=csv.DictWriter(f,fieldnames=['dataset','variant','step','rmse','turn','missing','long_gap'])
                w.writeheader();w.writerows(rows)
        tmp.replace(root/name)
if __name__=='__main__':
    root=Path(sys.argv[1])
    while True:
        finished=all((root/(b+'.exit')).exists() for b in ['cvct','nclt'])
        render(root)
        if finished or '--watch' not in sys.argv:break
        time.sleep(10)
    print((root/'summary.md').read_text())
