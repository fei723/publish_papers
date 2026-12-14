"""Resume official sensor/GT downloads without overwriting existing files."""
from pathlib import Path
import concurrent.futures,subprocess,sys,os
URL='https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu'
def get(item):
    folder,file=item
    p=root/file
    if not p.exists():
        tmp=p.with_suffix(p.suffix+'.part')
        subprocess.run(['curl','-fsSL','--retry','3','--connect-timeout','15','--speed-time','60','--speed-limit','1024','-C','-','-o',str(tmp),f'{URL}/{folder}/{file}'],check=True)
        if file.endswith('.gz'):subprocess.run(['gzip','-t',str(tmp)],check=True)
        os.replace(tmp,p)
    print(file,p.stat().st_size,flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
    dates=sorted(p.stem for p in Path('inputs/filternet_datasets_v1/processed/nclt_gps').glob('*/*.npz'))
    assert len(set(dates))==len(dates)==27
    jobs=[q for d in dates for q in [('sensor_data',d+'_sen.tar.gz'),('ground_truth','groundtruth_'+d+'.csv')]]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(get,jobs))
