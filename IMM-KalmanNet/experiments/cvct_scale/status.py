from pathlib import Path
from statistics import mean,stdev
import os,json
root=Path(os.environ.get('OUT',Path(__file__).resolve().parents[5]/'output/cvct_scale_pilot_20261214'))
methods=['immkn','knet','split','ensknets','attensknets']
def read(path):
    return json.loads(path.read_text())
print('Test position RMSE (m) | seed 17 / 29 / 41 | mean ± SD')
count=0
for path in sorted(root.glob('IMM_*/test.json')):
    print(path.parent.name,round(read(path)['mean'],4))
for n in [20,500,2000]:
    for method in methods:
        results=[];cells=[]
        for seed in [17,29,41]:
            folder=root/f'{n}_{seed}_{method}'
            test=folder/'test.json'
            if test.exists():
                results.append(read(test)['mean'])
                cells.append(f'{results[-1]:.4f}')
                count+=1
                continue
            key='pair' if method.endswith('ensknets') else method
            log=root/f'{n}_{seed}_{key}.log'
            stage='queued'
            if log.is_file():
                lines=log.read_text().splitlines()
                stage='running'
                if any('Traceback' in x for x in lines):stage='FAILED'
                elif (folder/'done.json').exists():stage='fitted'
                elif lines:
                    line=lines[-1].split()
                    if line[0].isdigit():stage=line[0]
                    elif line[0].startswith('{'):stage=line[1].strip(',')
                    else:stage=' '.join(line[:2]).replace("{'step':",'val')
            cells.append(stage)
        agg=f'{mean(results):.4f} ± {stdev(results):.4f}' if len(results)==3 else ''
        print(f'{n:4d} {method:12s}', ' / '.join(cells),agg)
print(f'Completed neural test runs: {count}/45')
