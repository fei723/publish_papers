"""Reuse unchanged four-model algebra, isolate robot-specific records/provenance."""
from dataclasses import replace
import json
from thor.dataset import load_dataset as load_thor


def load_dataset(path):
    spec,train,val,test,source=load_thor(path)
    source.update(dataset='THOR-MAGNI DARKO_Robot',reference='Official robot rigid-body centroid; semi-synthetic position observations')
    return replace(spec,name='thor_magni_robot'),train,val,test,source


def load_holdouts(path):
    import numpy as np
    manifest=json.loads((path/'records.json').read_text())
    with np.load(path/'records.npz') as packed:
        return [dict(**r,x=packed[r['key']].copy()) for r in manifest['records'] if r['split'] in ['test','external_test']]
