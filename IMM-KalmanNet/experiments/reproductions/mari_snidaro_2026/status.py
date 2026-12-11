"""Read paper reproduction stages without importing torch."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent/'runs'
for p in sorted(root.glob('*/status.json')):
 d=json.loads(p.read_text());print(p.parent.name,':',d['phase'])
 for key in ['generating_split','generated','total','expert','epoch','batch','batches','latest_train_loss','seconds','reason']:
  if key in d:print(f'  {key}: {d[key]}')
 for j in d.get('jobs',[]):print(' ',j['profile'],j['status'])
