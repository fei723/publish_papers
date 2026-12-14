"""Exploratory inference-time ablation after observing validation diagnostics."""
import json,sys
from pathlib import Path
import torch
from . import pilot

if __name__=='__main__':
    torch.set_num_threads(1)
    folder=Path(sys.argv[1])
    pilot.robot=False
    pilot.s,(_,pilot.val,pilot.test),_=pilot.dataset('cvct')
    stats={}
    for seed in [17,29,41]:
        state=torch.load(folder/f'{seed}_100.pt',map_location='cpu',weights_only=True)
        state['head.weight'][0].zero_()
        state['head.bias'][0].zero_()
        state={k:v.numpy() for k,v in state.items()}
        stats[seed]=pilot.evaluate(('no_q','test',state))
    print(stats)
    (folder/'no_q.json').write_text(json.dumps(stats,indent=2))
