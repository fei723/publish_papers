"""Read full-run status without importing PyTorch or needing a GPU."""
import argparse,json
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();file=a.run_root/'status.json'
 if not file.exists():raise SystemExit('Run has not started: '+str(file))
 d=json.loads(file.read_text());print(d.get('state'),d.get('phase'));print('train',d.get('trained',0),'/',48,'evaluate',d.get('evaluated',0),'/',145)
 active=d.get('active')
 if active:
  print('active:',active)
  folder=Path(active['output'])
  files=sorted(folder.rglob('training.json'),key=lambda p:p.stat().st_mtime)
  if files:
   x=json.loads(files[-1].read_text());print('validation:',files[-1].parent.name,x.get('history',[])[-1:])
  logs=sorted(folder.rglob('loss.jsonl'),key=lambda p:p.stat().st_mtime)
  if logs:
   with logs[-1].open('rb') as f:
    f.seek(0,2);end=f.tell();f.seek(max(0,end-8192));lines=f.read().decode(errors='replace').splitlines()
   if lines:print('latest train:',lines[-1])
 if d.get('error'):print('error:',d['error'])
 print('log:',a.run_root/'supervisor.log')


if __name__=='__main__':main()
