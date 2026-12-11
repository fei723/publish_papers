"""Extract every robot trajectory, including static/short/invalid portions, from local ZIP.
No people, eye tracking, image, individual reflector or map data is copied.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def extract(source,output):
    output.mkdir(parents=True,exist_ok=False)
    dest=output/'recordings';dest.mkdir()
    entries=[];audits=[]
    with zipfile.ZipFile(source) as archive:
        names=sorted(n for n in archive.namelist() if '/CSVs_Scenarios/' in n and n.endswith('.csv'))
        for member in names:
            with archive.open(member) as raw:
                reader=csv.reader(io.TextIOWrapper(raw,encoding='utf-8-sig',newline=''))
                rows=[next(reader) for _ in range(16)];columns=next(reader)
            header={r[0]:[x for x in r[1:] if x!=''] for r in rows}
            session=header['FILE_ID'][0]
            match=re.fullmatch(r'(\d+)_SC(\d)([AB]?)_R(\d+)',session)
            if match is None:
                raise ValueError('Unexpected session: '+session)
            date,scenario,condition,_=match.groups()
            roles=dict(zip(header.get('BODY_NAMES',[]),header.get('BODY_ROLES',[])))
            agents=sorted({c[:-len(' Centroid_X')] for c in columns if c.endswith(' Centroid_X') and 'robot' in c.lower()})
            if not agents:
                audits.append(dict(session=session,robot_columns=False,member=member));continue
            for agent in agents:
                use=['Frame','Time']+[f'{agent} Centroid_{a}' for a in 'XYZ']+[f'{agent} R{i}' for i in range(9)]
                missing=set(use)-set(columns)
                if missing:
                    raise ValueError(f'Missing robot fields: {session} {missing}')
                with archive.open(member) as raw:
                    frame=pd.read_csv(raw,header=16,usecols=use)
                duplicate=int(frame.Frame.duplicated().sum());frame=frame.drop_duplicates('Frame')
                xyz=frame[[f'{agent} Centroid_{a}' for a in 'XYZ']].to_numpy(float)*.001
                rot=frame[[f'{agent} R{i}' for i in range(9)]].to_numpy(float).reshape(-1,3,3).transpose(0,2,1)
                t=frame.Time.to_numpy(float);ids=frame.Frame.to_numpy(np.int64)
                valid=np.isfinite(xyz).all(1)&np.any(xyz!=0,axis=1)&np.isfinite(rot).all((1,2))
                inds=np.flatnonzero(valid)
                proper=np.zeros(len(t),dtype=bool)
                proper[inds]=(np.linalg.norm(rot[inds].transpose(0,2,1)@rot[inds]-np.eye(3),axis=(1,2))<=.05)&(abs(np.linalg.det(rot[inds])-1)<=.05)
                valid &= proper
                path=dest/f'{session}__{agent}.npz'
                np.savez_compressed(path,frame=ids,time_s=t,position_m=xyz,rotation=rot,valid_pose=valid)
                split='static_reference' if scenario in ('1','2') else 'external_test' if scenario in ('4','5') else 'train' if date in ('120522','130522') else 'validation' if date=='170522' else 'test' if date=='180522' else 'unassigned'
                entry=dict(session=session,agent=agent,role=roles.get(agent),scenario=scenario,condition=condition,date=date,
                    split_recommendation=split,file=path.relative_to(output).as_posix(),frames=len(t),valid_pose_count=int(valid.sum()),
                    duplicate_frames_removed=duplicate,member=member,member_crc32=archive.getinfo(member).CRC,
                    duration_s=float(t[-1]-t[0]),sha256=sha(path),source_body_metadata_present=agent in roles)
                entries.append(entry);print(session,agent,len(t),split,flush=True)
    manifest=dict(version='thor_magni_robot_v1',source_url='https://zenodo.org/records/13865754',source_zip_name=source.name,
        source_zip_sha256=sha(source),source_zip_bytes=source.stat().st_size,source_csv_count=len(names),recordings=entries,audit=audits,
        units=dict(time_s='s',position_m='m',rotation='dimensionless, row-major 3x3 body-to-world matrix following official contiguous column order'),
        preservation='float64 positions/rotations/times; all source robot samples after first-occurrence frame dedup, including invalid/zero/NaN and stationary samples',
        exclusions='people, individual reflector markers, eye tracking, video, maps; no smoothing/interpolation or motion-based selection',
        robot_sensor_limit='rigid-body mocap reference; no robot wheel/IMU measurements inferred from this ZIP')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    files={p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'SHA256.json').write_text(json.dumps(files,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    extract(a.zip,a.output)
