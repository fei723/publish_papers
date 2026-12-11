"""One-time lossless extraction from archived inputs. Never select by model score."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
EXP=Path(__file__).resolve().parents[2]
SUITE=EXP/'comparison_suite'
sys.path.insert(0,str(SUITE))
from tasks.core_matrix.data import load_task
from tasks.sensor_datasets.runner import load_records


def digest_array(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def spec(task):
    return {k:np.asarray(getattr(task.spec,k)).tolist() if k!='name' else task.spec.name for k in ('a','h','q','r','transition','position','name')}


def dump(p,d):
    p.write_text(json.dumps(d,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'INDEX.json').exists():
        raise FileExistsError('Never overwrite a compact release')
    index={};checks={}
    for name in ('cvct','magni','mujoco','nclt'):
        task=load_task(name)
        dest=a.output/name;dest.mkdir()
        dump(dest/'spec.json',spec(task));dump(dest/'source.json',task.metadata)
        index[name]=dict(folder=name,counts={s:len(r) for s,r in task.splits.items()},state_dim=task.spec.h.shape[1])
        checks[name]={}
        for split,rows in task.splits.items():
            checks[name][split]=[dict(id=r['id'],x_sha256=digest_array(r['x']),mode_sha256=None if r.get('mode') is None else digest_array(r['mode'])) for r in rows]
        if name=='cvct':
            dump(dest/'generator.json',dict(steps=2500,seeds={'train':list(range(40000,40020)),'validation':list(range(50000,50008)),'test':list(range(70000,70050))},version='legacy-compatible-v1',note='Consume the original observation-noise RNG draw even though benchmark observations use independent seeds'))
        elif name=='magni':
            old=EXP/'artifacts/thor_magni_robot_20261211/processed'
            manifest=json.loads((old/'records.json').read_text());manifest.pop('tools_path',None)
            dump(dest/'records.json',manifest)
            with np.load(old/'records.npz') as z:
                np.savez_compressed(dest/'records.npz',**{k:z[k] for k in z.files})
            calibration=EXP/'artifacts/thor_magni_robot_20261211/calibration.json'
            dump(dest/'calibration.json',json.loads(calibration.read_text()))
        elif name=='mujoco':
            for split,rows in task.splits.items():
                np.savez_compressed(dest/f'{split}.npz',state=np.stack([r['x'] for r in rows]),mode=np.stack([r['mode'] for r in rows]))
                dump(dest/f'{split}.json',[dict(id=r['id'],group=r['group']) for r in rows])
        else:
            base=SUITE/'inputs/filternet_datasets_v1/processed'
            for sensor in ('gps','rtk'):
                dump(dest/f'protocol_{sensor}.json',json.loads((base/f'nclt_{sensor}/protocol.json').read_text()))
            for split in task.splits:
                folder=dest/split;folder.mkdir()
                gps={r['date']:r for r in load_records(base/'nclt_gps',split)}
                rtk={r['date']:r for r in load_records(base/'nclt_rtk',split)}
                for date,r in gps.items():
                    b=rtk[date]
                    for key in ('truth','controls','heading_truth'):
                        np.testing.assert_array_equal(r[key],b[key])
                    np.savez_compressed(folder/f'{date}.npz',truth=r['truth'],controls=r['controls'],heading_truth=r['heading_truth'],gps=r['observations'],rtk=b['observations'])
    dump(a.output/'INDEX.json',dict(version='core_inputs_v1',datasets=index,policy='lossless experiment-required arrays only; no raw .pt, teacher features, weights, duplicated sensor references or historical evaluations'))
    dump(a.output/'equivalence_reference.json',checks)
    manifest={p.relative_to(a.output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.output.rglob('*')) if p.is_file()}
    dump(a.output/'SHA256.json',manifest)


if __name__=='__main__':
    main()
