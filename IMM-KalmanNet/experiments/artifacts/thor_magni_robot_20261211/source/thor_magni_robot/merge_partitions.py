"""Merge disjoint clip shards; every filter resets per trajectory, noise uses global index."""
import argparse,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--parts',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();parts=sorted(d for d in a.parts.iterdir() if d.is_dir());assert parts and all((d/'COMPLETE').exists() for d in parts);rows=[];examples={};protocols=[];seconds=0
    for d in parts:
        protocol=json.loads((d/'protocol.json').read_text());protocols.append(dict(part=d.name,protocol=protocol));pack=json.loads((d/'evaluation.json').read_text());rows+=pack['runs'];seconds+=pack['seconds']
        with np.load(d/'examples.npz') as z:
            for k in z.files:
                if k in examples:np.testing.assert_array_equal(examples[k],z[k])
                examples[k]=z[k].copy()
    keys=[(r['trajectory'],r['noise_trial'],r['method']) for r in rows];assert len(keys)==len(set(keys))==75*3*7;assert len({r['trajectory'] for r in rows})==75
    assert len({p['protocol']['sigma'] for p in protocols})==len({p['protocol']['weight_sha256'] for p in protocols})==1
    rows.sort(key=lambda r:(r['trajectory'],r['noise_trial'],r['method']));a.output.mkdir(parents=True,exist_ok=False);(a.output/'evaluation.json').write_text(json.dumps(dict(runs=rows,seconds=seconds,execution='disjoint scalar-inference clip partitions; seconds is summed worker time'),indent=2)+'\n');np.savez_compressed(a.output/'examples.npz',**examples)
    (a.output/'protocol.json').write_text(json.dumps(dict(parts=protocols,merge='global clip-index noise seed; per-trajectory filter/network reset; no cross-trajectory state'),indent=2)+'\n');(a.output/'example_manifest.json').write_text((parts[0]/'example_manifest.json').read_text());(a.output/'COMPLETE').write_text('All 75 clips, 3 repeats, 7 methods; disjoint partition keys verified.\n');print(a.output,len(rows))
if __name__=='__main__':main()
