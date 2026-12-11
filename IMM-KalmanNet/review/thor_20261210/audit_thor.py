"""Read-only audit of the user's downloaded THOR 3D TSV subset."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np

EXPECTED={
'Exp_1_run_1.tsv':'194c74b1767a1741c677ce3b86f22c7a',
'Exp_1_run_2.tsv':'85c3fe1c57c7a9b969d564731b626672',
'Exp_1_run_3.tsv':'1865a74593b55d5e6dd06d010b3b598c',
'Exp_1_run_4.tsv':'a7a4c6fd66bdb979dda602398eb431ab',
'Exp_2_run_1.tsv':'4ad9a8459735f154e967231cc3bc3ef1',
'Exp_2_run_3.tsv':'10700da6296cde9a7c314e98da3203cc',
'Exp_2_run_4.tsv':'2e2b9cc92990ac79e63806796547ff04',
'Exp_2_run_5.tsv':'aa75966a3b9f4702a30c81dc9c2f2e04'}


def intervals(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return np.flatnonzero(edges==1),np.flatnonzero(edges==-1)


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();records=[]
 for file in sorted(a.root.glob('*.tsv')):
  with file.open() as f:
   headers=[next(f).rstrip('\n\r').split('\t') for _ in range(11)]
  meta={r[0]:r[1:] for r in headers[:-1]};names=meta['MARKER_NAMES'];frequency=float(meta['FREQUENCY'][0])
  data=np.loadtxt(file,skiprows=11,delimiter='\t');time=data[:,1];points=data[:,2:].reshape(len(data),len(names),3)
  valid=np.isfinite(points).all(2)&np.any(points!=0,axis=2)
  groups={name.rsplit(' - ',1)[0]:[] for name in names}
  for i,name in enumerate(names):groups[name.rsplit(' - ',1)[0]].append(i)
  humans=[]
  for group,index in groups.items():
   if not group.startswith('Helmet_'):continue
   available=valid[:,index].sum(1);mask=available>=3;starts,ends=intervals(mask);lengths=ends-starts
   anymask=available>0;anyindices=np.flatnonzero(anymask)
   fixed=index[int(np.argmax(valid[:,index].sum(0)))];fixedmask=valid[:,fixed];ds=np.arange(0,len(data),10)
   usable=fixedmask[ds];xy=points[ds,fixed,:2]*.001
   adjacent=usable[1:]&usable[:-1];speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)/.1
   # This is one fixed helmet marker for scale/motion diagnostics, NOT a body-center reference.
   motion=speed[adjacent];xyz=points[:,index,:][valid[:,index]]
   humans.append(dict(helmet=group,marker_count=len(index),any_marker_coverage=float(anymask.mean()),three_marker_coverage=float(mask.mean()),
    first_presence_s=float(time[anyindices[0]]) if len(anyindices) else None,last_presence_s=float(time[anyindices[-1]]) if len(anyindices) else None,
    continuous_3marker_segments_ge10s=int(np.sum(lengths>=10*frequency)),continuous_3marker_segments_ge20s=int(np.sum(lengths>=20*frequency)),longest_3marker_segment_s=float(lengths.max()/frequency) if len(lengths) else 0,
    fixed_marker_name=names[fixed],fixed_marker_coverage=float(fixedmask.mean()),fixed_marker_speed_m_s_quantiles=np.quantile(motion,[.5,.95,.99]).tolist() if len(motion) else None,
    raw_xyz_min=xyz.min(0).tolist() if len(xyz) else None,raw_xyz_max=xyz.max(0).tolist() if len(xyz) else None))
  md5=hashlib.md5(file.read_bytes()).hexdigest()
  row=dict(file=file.name,size_bytes=file.stat().st_size,md5=md5,matches_official_md5=md5==EXPECTED.get(file.name),
   frames=len(data),declared_frames=int(meta['NO_OF_FRAMES'][0]),frequency_hz=frequency,time_start_s=float(time[0]),time_end_s=float(time[-1]),duration_s=float(time[-1]-time[0]),
   actual_dt_median_s=float(np.median(np.diff(time))),timestamp_nonincreasing=int(np.sum(np.diff(time)<=0)),marker_count=len(names),marker_groups=list(groups),humans=humans,
   coordinate_triples_all_zero=int(np.sum(np.all(points==0,axis=2))),coordinate_triples_nonfinite=int(np.sum(~np.isfinite(points).all(2))))
  records.append(row);print(file.name,'frames',len(data),'seconds',round(row['duration_s'],2),'groups',list(groups),'MD5',row['matches_official_md5'],flush=True)
 result=dict(root=str(a.root),scope='Read-only raw-file audit; no training or paper edits; available markers are not detector recall',unit_assessment='Values divided by 1000 for scale diagnostics; raw TSV omits unit header; verify against official 6D reference before formal use',
  duration_minutes=sum(r['duration_s'] for r in records)/60,frames=sum(r['frames'] for r in records),files=records,
  helmet_recording_pairs=sum(len(r['humans']) for r in records),continuous_3marker_segments_ge20s=sum(h['continuous_3marker_segments_ge20s'] for r in records for h in r['humans']),
  statistical_note='Helmets and segments in the same recording are correlated; segments are not independent participants or sessions')
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 print('SUMMARY',result['duration_minutes'],'minutes',result['frames'],'frames',result['helmet_recording_pairs'],'helmet-recording pairs',result['continuous_3marker_segments_ge20s'],'strict continuous >=20s segments')
if __name__=='__main__':main()
