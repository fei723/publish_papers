"""Prepare all qualifying session-disjoint THOR 6D head-center trajectory clips."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def runs(mask):
 edges=np.diff(np.r_[False,mask,False].astype(int))
 return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))


def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--protocol',type=Path,default=Path(__file__).with_name('protocol.json'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 protocol=json.loads(a.protocol.read_text());split_by_session={session:split for split,sessions in protocol['splits'].items() for session in sessions};arrays={};records=[];audit=[]
 for session,split in split_by_session.items():
  file=a.raw/(session+'_6D.tsv')
  with file.open() as f:lines=[next(f).rstrip('\r\n').split('\t') for _ in range(11)]
  meta={row[0]:row[1:] for row in lines[:-1]};columns=lines[-1];assert float(meta['FREQUENCY'][0])==100
  names=[f'Helmet_{i}' for i in range(2,11)];starts=[columns.index(name+' X') for name in names];use=[0,1]+[c+k for c in starts for k in [0,1,2,6]]
  data=np.loadtxt(file,delimiter='\t',skiprows=11,usecols=use);assert len(data)==int(meta['NO_OF_FRAMES'][0]);assert np.allclose(np.diff(data[:,1]),.01,atol=1e-5)
  bodies=data[:,2:].reshape(len(data),9,4);count=len(data)//10;bins=np.arange(count)*10
  file_audit=dict(session=session,split=split,frames=len(data),md5=hashlib.md5(file.read_bytes()).hexdigest(),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),people=[])
  for j,name in enumerate(names):
   xyz=bodies[:,j,:3]*.001;residual=bodies[:,j,3]
   valid=np.isfinite(xyz).all(1)&np.any(xyz!=0,axis=1)&np.isfinite(residual)&(residual>=0)&(residual<=10)
   mask=valid[:count*10].reshape(count,10).all(1);xy=xyz[bins,:2];jumps=(np.linalg.norm(np.diff(xy,axis=0),axis=1)>.5)&mask[:-1]&mask[1:]
   mask[1:][jumps]=False
   if valid.any():assert .5<float(np.median(xyz[valid,2]))<2.5,'Unit or column parsing error'
   before=len(records)
   for first,end in runs(mask):
    for at in range(first,end,401):
     stop=min(end,at+401)
     if stop-at<201:continue
     pos=xy[at:stop];velocity=np.vstack([np.zeros(2),np.diff(pos,axis=0)/.1]);state=np.c_[pos[:,0],velocity[:,0],pos[:,1],velocity[:,1]]
     key=f'r{len(records):04d}';arrays[key]=state
     record=dict(id=f'{session}:{name}:{int(data[bins[at],0])}',key=key,session=session,helmet=name,split=split,samples=len(state),start_frame=int(data[bins[at],0]),start_s=float(data[bins[at],1]),end_s=float(data[bins[stop-1],1]),duration_s=(len(state)-1)*.1)
     records.append(record)
   file_audit['people'].append(dict(helmet=name,valid_raw_fraction=float(valid.mean()),valid_bins=int(mask.sum()),jump_splits=int(jumps.sum()),selected_clips=len(records)-before))
  audit.append(file_audit);print(session,split,'clips',sum(r['session']==session for r in records),flush=True)
 assert all(any(r['split']==split for r in records) for split in ['train','validation','test'])
 np.savez_compressed(a.output/'records.npz',**arrays)
 manifest=dict(protocol=protocol,records=records,audit=audit,units='meters; rigid-body centers from official 6D TSV, residuals filtered at 10mm',mode_labels=None,reference_velocity='backward differences; initial velocity reference zero; offline only')
 (a.output/'records.json').write_text(json.dumps(manifest,indent=2)+'\n');(a.output/'protocol.json').write_text(a.protocol.read_text())
 print('COUNTS',{split:sum(r['split']==split for r in records) for split in ['train','validation','test']})
if __name__=='__main__':main()
