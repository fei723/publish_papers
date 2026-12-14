"""Summarize date-macro errors. Seeds are repeated fits, not additional dates."""
import json,sys,statistics as st
from pathlib import Path

def report(root):
    rows=json.loads((root/'test.json').read_text())
    metrics=['rmse','turn','missing','long_gap','yaw']
    def stats(name):
        return [st.mean(v[k] for v in rows[name]['dates'].values()) for k in metrics]
    base=stats('IMM-EKF')
    lines=['# NCLT 22/2/3 · 七维 IMM-EKF','',
           '各日期先独立计算，再对 3 个测试日期等权平均。神经分支报告 3 个种子的均值与样本标准差。第 0 步表示验证集选中解析初始解。最长缺测段按各日期独立选取。','',
           '|分支|选中步数 17 / 29 / 41|位置 m|转弯 m|GPS 缺测 m|最长缺测段 m|航向 °|',
           '|---|---|---|---|---|---|---|',
           '|IMM-EKF|—|'+'|'.join(f'{v:.3f}' for v in base)+'|']
    for arm in ['full','gyro','gps','pi']:
        ids=[f'{arm}_{s}' for s in (17,29,41)]
        steps=' / '.join(str(rows[i]['step']) for i in ids)
        vals=[f'{st.mean(v):.3f} ± {st.stdev(v):.3f}' for v in zip(*(stats(i) for i in ids))]
        lines.append('|'+ '|'.join([arm,steps,*vals])+'|')
    lines+=['','|测试日|IMM-EKF 位置 RMSE / m|完整组均值 / m|','|---|---|---|']
    for d,r in rows['IMM-EKF']['dates'].items():
        avg=st.mean(rows[f'full_{s}']['dates'][d]['rmse'] for s in (17,29,41))
        lines.append(f"|{d}|{r['rmse']:.3f}|{avg:.3f}|")
    text='\n'.join(lines)+'\n'
    (root/'summary.md').write_text(text)
    print(text)
if __name__=='__main__':report(Path(sys.argv[1]))
