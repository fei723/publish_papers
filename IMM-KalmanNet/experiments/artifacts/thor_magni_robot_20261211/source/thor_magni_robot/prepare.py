"""Read actual DARKO rigid-body poses from local zip using official schema."""
import argparse,csv,hashlib,io,json,re,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd


def intervals(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))


def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--tools',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.tools));from thor_magni_tools.utils.load import preprocessing_header_magni,load_csv_metadata_magni
    protocol=json.loads(Path(__file__).with_name('protocol.json').read_text());arrays={};records=[];audit=[];official_check=None
    with zipfile.ZipFile(a.zip) as z:
        for name in sorted(n for n in z.namelist() if '/CSVs_Scenarios/' in n and n.endswith('.csv')):
            with z.open(name) as f:
                reader=csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''));header={}
                for _ in range(16):
                    row=next(reader);header[row[0]]=[int(v) if v.isnumeric() else v for v in row[1:] if v!='']
                columns=next(reader)
            meta=preprocessing_header_magni(header);bodies=meta['SENSOR_DATA']['TRAJECTORIES']['METADATA'];session=header['FILE_ID'][0];match=re.fullmatch(r'(\d+)_SC(\d)([AB]?)_R(\d)',session);assert match,session
            date,sc,condition,run=match.groups();body=bodies.get('DARKO_Robot');entry=dict(session=session,scenario=sc,condition=condition,role=body['ROLE'] if body else None,zip_member=name,crc32=z.getinfo(name).CRC)
            if not body or sc in ['1','2']:
                entry['excluded']='stationary scenario or robot absent';audit.append(entry);continue
            assert body['NUMBER_OF_MARKERS']==7
            split='external_test' if sc in ['4','5'] else next(k for k,v in protocol['splits'].items() if k!='external_test' and date in v['dates'])
            use=['Frame','Time']+[f'DARKO_Robot Centroid_{axis}' for axis in 'XYZ']+[f'DARKO_Robot R{i}' for i in range(9)]
            with z.open(name) as f:d=pd.read_csv(f,header=16,usecols=use)
            duplicates=int(d.Frame.duplicated().sum());d=d.drop_duplicates('Frame');assert len(d)>100
            if official_check is None:
                sample=a.output/'official_schema_check.csv'
                with z.open(name) as src,sample.open('wb') as dst:
                    import shutil;shutil.copyfileobj(src,dst)
                full,official_header=load_csv_metadata_magni(str(sample));np.testing.assert_array_equal(d.Frame.to_numpy(),full.Frame.to_numpy());np.testing.assert_allclose(d[use[2:]].to_numpy(),full[use[2:]].to_numpy(),equal_nan=True);sample.unlink();official_check=dict(session=session,official_loader_matches=True)
            xyz=d[[f'DARKO_Robot Centroid_{axis}' for axis in 'XYZ']].to_numpy(float)*.001;t=d.Time.to_numpy(float);frames=d.Frame.to_numpy(int);rot=d[[f'DARKO_Robot R{i}' for i in range(9)]].to_numpy(float).reshape(-1,3,3).transpose(0,2,1)
            valid=np.isfinite(xyz).all(1)&np.any(xyz!=0,axis=1)&np.isfinite(rot).all((1,2));finite=np.flatnonzero(valid);orth=np.full(len(d),np.inf);det=np.zeros(len(d));orth[finite]=np.linalg.norm(rot[finite].transpose(0,2,1)@rot[finite]-np.eye(3),axis=(1,2));det[finite]=np.linalg.det(rot[finite]);valid&=(orth<=.05)&(np.abs(det-1)<=.05)
            assert np.median(np.diff(t))>.0099 and np.median(np.diff(t))<.0101
            count=len(d)//10;bins=np.arange(count)*10;mask=valid[:count*10].reshape(count,10).all(1);continuous=(np.abs(np.diff(t)-.01)<1e-5)&(np.diff(frames)==1);raw_ok=np.r_[True,continuous];mask&=raw_ok[:count*10].reshape(count,10).all(1)
            xy=xyz[bins,:2];jumps=(np.linalg.norm(np.diff(xy,axis=0),axis=1)>.3)&mask[:-1]&mask[1:];mask[1:][jumps]=False;before=len(records)
            for first,end in intervals(mask):
                for at in range(first,end,401):
                    stop=min(end,at+401)
                    if stop-at<201:continue
                    pos=xy[at:stop];velocity=np.vstack([np.zeros(2),np.diff(pos,axis=0)/.1]);state=np.c_[pos[:,0],velocity[:,0],pos[:,1],velocity[:,1]];key=f'r{len(records):04d}';arrays[key]=state
                    records.append(dict(id=f'{session}:DARKO_Robot:{frames[bins[at]]}',key=key,session=session,helmet='DARKO_Robot',agent='DARKO_Robot',split=split,scenario=sc,condition=condition,cohort='SC'+sc+condition,role=body['ROLE'],date=date,samples=len(state),start_s=float(t[bins[at]]),end_s=float(t[bins[stop-1]]),duration_s=(len(state)-1)*.1,start_frame=int(frames[bins[at]]),path_length_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),speed_p95_m_s=float(np.quantile(np.linalg.norm(velocity,axis=1),.95))))
            entry.update(split=split,frames=len(d),duplicates_removed=duplicates,valid_fraction=float(valid.mean()),jump_splits=int(jumps.sum()),clips=len(records)-before);audit.append(entry);print(session,split,entry['clips'],flush=True)
    assert all(any(r['split']==s for r in records) for s in ['train','validation','test','external_test'])
    digest=hashlib.sha256()
    with a.zip.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
    manifest=dict(dataset='THOR-MAGNI DARKO_Robot',protocol=protocol,records=records,audit=audit,official_loader_check=official_check,zip_sha256=digest.hexdigest(),tools_path=str(a.tools),units='meters',mode_labels=None,reference='QTM robot rigid-body centroid; no robot IMU/odometry in local zip',velocity='backward differences offline reference only')
    np.savez_compressed(a.output/'records.npz',**arrays);(a.output/'records.json').write_text(json.dumps(manifest,indent=2)+'\n');(a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('COUNTS',{s:sum(r['split']==s for r in records) for s in ['train','validation','test','external_test']},flush=True)
if __name__=='__main__':main()
