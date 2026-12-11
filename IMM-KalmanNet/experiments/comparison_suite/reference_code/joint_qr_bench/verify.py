"""Verify exact old inputs, all formal holdouts and learned causal scalar replay."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from joint_qr_bench.data import load
from joint_qr_bench.model import QRNet,rollout
from revision.run_benchmark import observation


def main():
    p=argparse.ArgumentParser();p.add_argument('--artifact',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);check={};total=0;failures=0
    for kind in ['cvct','rml','mujoco']:
        spec,tr,val,test,meta=load(kind,a.artifact);train_hash={hashlib.sha256(r['x'].tobytes()).hexdigest() for r in tr};val_hash={hashlib.sha256(r['x'].tobytes()).hexdigest() for r in val};test_hash={hashlib.sha256(r['x'].tobytes()).hexdigest() for r in test};assert not train_hash&test_hash and not val_hash&test_hash;example=np.load(a.runs/f'evaluation/{kind}_seed17/example.npz');old=np.load(a.artifact/f'runs/final_{kind}_seed17/example.npz');np.testing.assert_array_equal(example['truth'],old['truth']);np.testing.assert_array_equal(example['observation'],old['observation']);np.testing.assert_array_equal(example['observation'],observation(test[0],spec,81000));bundle=torch.load(a.runs/f'models/{kind}_seed17/weights.pt',map_location='cpu',weights_only=False);net=QRNet(**bundle['config']);net.load_state_dict(bundle['state']);net.eval();y=example['observation']
        def infer(z):
            with torch.inference_mode():return rollout(torch.as_tensor(z[None],dtype=torch.float64),spec,net)[0][0].numpy()
        full=infer(y);np.testing.assert_array_equal(full,example['Joint_QR']);prefix=y[:50].copy();later=y[:50].copy();later[30:]+=10;np.testing.assert_array_equal(infer(prefix)[:30],infer(later)[:30]);rows=[]
        for seed in [17,29,41]:
            directory=a.runs/f'evaluation/{kind}_seed{seed}';assert (directory/'COMPLETE').exists();part=json.loads((directory/'evaluation.json').read_text())['runs'];assert {r['trajectory'] for r in part}=={r['id'] for r in test};assert len(part)==(90 if kind=='mujoco' else 50);rows+=part
        f=sum(r['failed'] for r in rows);check[kind]=dict(trajectories=len(test),runs=len(rows),failures=f,same_original_inputs=True,trained_prefix_causal=True,saved_scalar_replay_exact=True,selected_updates={str(s):json.loads((a.runs/f'models/{kind}_seed{s}/training.json').read_text())['selected_step'] for s in [17,29,41]});total+=len(rows);failures+=f
    assert total==570;a.output.write_text(json.dumps(dict(datasets=check,total_candidate_runs=total,failures=failures,checks='passed',scope='previously inspected formal holdouts; separate architecture retraining, no paper changes'),indent=2)+'\n');print(json.dumps(check,indent=2),flush=True)
if __name__=='__main__':main()
