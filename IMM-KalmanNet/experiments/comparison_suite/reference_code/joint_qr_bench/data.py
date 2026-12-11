"""Exact original data splits, baseline parameters and observations."""
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from revision.run_benchmark import dataset


def load(kind,artifact):
    artifact=Path(artifact);data=artifact/'data/rml7_selected.csv.gz' if kind=='rml' else artifact/'data/mujoco_10hz' if kind=='mujoco' else None
    spec,tr,val,test,source=dataset(kind,data,30 if kind=='mujoco' else 50,'physical_heading' if kind=='rml' else 'legacy',201 if kind=='rml' else 70000 if kind=='cvct' else None)
    protocol=json.loads((artifact/f'runs/final_{kind}_seed17/protocol.json').read_text());spec=replace(spec,q=np.array(protocol['q']),r=np.array(protocol['r']),transition=np.array(protocol['transition']))
    dyn=[2,3] if kind=='rml' else [1,3];scale=np.maximum(np.std(np.concatenate([r['x'][:,dyn] for r in tr]),axis=0),1e-3)
    return spec,tr,val,test,dict(source=source,frozen_baseline=protocol,dynamic_indices=dyn,dynamic_scale=scale.tolist())
