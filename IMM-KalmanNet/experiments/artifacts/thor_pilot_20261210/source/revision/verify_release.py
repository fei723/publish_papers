"""Verify the packaged independent holdout records with the standard library."""
import argparse,hashlib,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);a=p.parse_args();root=a.archive.resolve();count=0
 for line in (root/'CHECKSUMS.sha256').read_text().splitlines():
  expected,name=line.split('  ',1);file=(root/name).resolve()
  if not file.is_relative_to(root):raise ValueError('Unsafe archive path')
  assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,name;count+=1
 total=0
 for kind,trajectories,trials in [('cvct',50,1),('rml',50,1),('mujoco',30,3)]:
  for seed in [17,29,41]:
   path=root/'runs'/f'final_{kind}_seed{seed}';protocol=json.loads((path/'protocol.json').read_text());d=json.loads((path/'evaluation.json').read_text())
   assert (path/'COMPLETE').exists();assert protocol['training_seed']==seed and protocol['test_trajectories']==trajectories and protocol['noise_trials']==trials
   methods=8 if seed==17 else 1;assert len(d['runs'])==trajectories*trials*methods
   for row in d['runs']:
    assert not row['failed'],(kind,seed,row)
    assert row['samples']>0
    if 'diagnostics' in row and row['diagnostics']:
     assert row['diagnostics']['max_joint_marginal_error']<1e-10
     assert row['diagnostics']['min_posterior_eigenvalue']>0
   total+=len(d['runs'])
 assert total==1900
 print(f'Verified {count} artifact checksums, {total} complete method-run records, 130 independent holdout trajectories.')
if __name__=='__main__':main()
