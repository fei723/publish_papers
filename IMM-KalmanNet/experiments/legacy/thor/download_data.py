"""Download official rigid-body references without changing the user's raw markers."""
import argparse,concurrent.futures,hashlib,json,time
from pathlib import Path
import requests
HASHES={
'Exp_1_run_1_6D.tsv':'07d27e615760b52a44b8e6f29f7a843a',
'Exp_1_run_2_6D.tsv':'917f578199d6e899b94d04093c3658c4',
'Exp_1_run_3_6D.tsv':'498b11b242877a11be0ee6c68f0b676c',
'Exp_1_run_4_6D.tsv':'46594cfc5a5067de30d99804c352fb81',
'Exp_2_run_1_6D.tsv':'c8ca6ab922036601e95de083d4fa387b',
'Exp_2_run_3_6D.tsv':'c8e5bb88c35dc1bb5a6c573b21bf2326',
'Exp_2_run_4_6D.tsv':'4df7fcd3bf23c1ce7886d1b2beb0b169',
'Exp_2_run_5_6D.tsv':'7781a25bfcce06cbefe72110c024c25b'}

def download(directory,name,expected):
 target=directory/name;url='https://zenodo.org/records/3382145/files/'+name+'?download=1'
 if target.exists() and hashlib.md5(target.read_bytes()).hexdigest()==expected:return dict(file=name,url=url,md5=expected,cached=True)
 for attempt in range(3):
  part=target.with_suffix('.part')
  try:
   with requests.get(url,stream=True,timeout=(20,90)) as response:
    response.raise_for_status()
    with part.open('wb') as f:
     for chunk in response.iter_content(1024*1024):f.write(chunk)
   actual=hashlib.md5(part.read_bytes()).hexdigest()
   if actual!=expected:raise ValueError(f'MD5 mismatch: {name} {actual}')
   part.rename(target);print('DOWNLOADED',name,target.stat().st_size,flush=True)
   return dict(file=name,url=url,md5=actual,size=target.stat().st_size)
  except Exception as e:
   print('RETRY',name,attempt+1,str(e),flush=True)
   if attempt==2:raise
   time.sleep(2)

def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(lambda item:download(args.output,*item),HASHES.items()))
 (args.output/'download_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
