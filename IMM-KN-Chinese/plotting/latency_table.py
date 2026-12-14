"""Rebuild the CPU timing table from the recorded per-step elapsed times."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
with (root/'results/repeated/timing/steps.csv').open() as f:
    rows=list(csv.DictReader(f))
with (root/'results/repeated/timing/ens_steps.csv').open() as f:
    rows.extend(csv.DictReader(f))
def values(b,k):
    data=[r for r in rows if r['dataset']==b and r['method']==k]
    for seed in ['17','29','41']:
        assert [int(r['frame']) for r in data if r['run']==seed]==list(range(2,2500 if b=='cvct' else 400))
    v=np.array([int(r['ns']) for r in data])*1e-6
    return [f'{v.mean():.3f}',f'{np.percentile(v,95):.3f}']
text=r'''\begin{table}[!htbp]\centering\small
\caption{Single-thread CPU latency per filter step (ms).}\label{tab:latency}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}
\toprule
& \multicolumn{2}{c}{CV/CT} & \multicolumn{2}{c}{Slash MuJoCo}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Method & Mean & P95 & Mean & P95\\
\midrule
'''
for k,name in zip(['IMM_calibrated','IMM_adaptive','knet','split','ensknets','ours'],['Calibrated IMM','Adaptive IMM','KalmanNet','Split-KalmanNet','EnsKNets','IMM-KN']):
    text+=' & '.join([name]+values('cvct',k)+values('mujoco',k))+r'\\'+'\n'
text+=r'''\bottomrule
\end{tabular*}
\par\smallskip\parbox{\linewidth}{\footnotesize P95 denotes the 95th percentile over 7,494 CV/CT or 1,194 MuJoCo steps per method. All timed samples are retained.}
\end{table}
'''
(root/'tables/latency.tex').write_text(text)
