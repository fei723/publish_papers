"""THOR position-only adapter, retaining the current internal-parameter learner."""
import hashlib,json
from pathlib import Path
import numpy as np
from revision.consistent_imm import Spec


def load_dataset(path):
 path=Path(path);manifest=json.loads((path/'records.json').read_text());dt=.1;cv=np.eye(4);cv[0,1]=cv[2,3]=dt;matrices=[cv]
 for rate in [1.,-1.]:
  s,c=np.sin(rate*dt),np.cos(rate*dt)
  matrices.append(np.array([[1,s/rate,0,-(1-c)/rate],[0,c,0,-s],[0,(1-c)/rate,1,s/rate],[0,s,0,c]]))
 damp=cv.copy();damp[1,1]=damp[3,3]=.2;matrices.append(damp)
 spec=Spec(np.array(matrices),np.eye(4)[[0,2]],np.full((4,4),.02)+np.eye(4)*.92,np.eye(4)*.001,np.eye(2)*.05**2,(0,2),'thor')
 with np.load(path/'records.npz') as packed:
  records=[dict(id=r['id'],x=packed[r['key']].copy(),mode=None,session=r['session'],helmet=r['helmet'],reference=r) for r in manifest['records']]
 groups=[[r for r in records if r['reference']['split']==split] for split in ['train','validation','test']]
 source=dict(dataset='THOR',processed_sha256=hashlib.sha256((path/'records.npz').read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((path/'records.json').read_bytes()).hexdigest(),protocol=manifest['protocol'],counts=dict(zip(['train','validation','test'],map(len,groups))),mode_labels='No official CV/CT/damping labels; not scored',reference='official helmet rigid-body position')
 return spec,*groups,source
