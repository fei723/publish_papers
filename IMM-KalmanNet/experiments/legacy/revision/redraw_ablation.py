"""Redraw the module-ablation figure only; leave all other plots, tables and experiments intact."""
import argparse,json,sys,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.summarize_final import per_trajectory,KINDS,TITLES,ABL,COLORS
from revision.ablation_plot import ablation_figure


def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=ROOT/'artifacts/revision_20261210/runs');p.add_argument('--output',type=Path,default=ROOT/'reports/final_revision_20261210');p.add_argument('--sync-manuscripts',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.spines.top':True,'axes.spines.right':True,'axes.edgecolor':'black','axes.linewidth':.8,'pdf.fonttype':42,'savefig.facecolor':'white'})
 groups=[];export={}
 for kind in KINDS:
  rows=json.loads((a.runs/f'final_{kind}_seed17/evaluation.json').read_text())['runs']
  base=per_trajectory(rows,'IMM_calibrated');data=[];export[kind]={}
  for method in ABL:
   values=per_trajectory(rows,method);ids=sorted(set(base)&set(values));ratio=np.array([values[i]/base[i] for i in ids]);data.append(ratio)
   export[kind][method]=dict(trajectory_ids=ids,ratios=ratio.tolist())
  groups.append(data)
 fig=ablation_figure(groups,[COLORS[m] for m in ABL],TITLES)
 for ext in ['pdf','png']:fig.savefig(a.output/f'final_ablation.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
 (a.output/'ablation_plot_data.json').write_text(json.dumps(dict(sampling='One ratio per independent trajectory; seed17; average robot noise repeats first',density='Scott KDE within observed support; each violin normalized to equal maximum width',points='All trajectories; fixed horizontal-only jitter; no trimming',datasets=export),indent=2)+'\n')
 if a.sync_manuscripts:
  for directory in ['manuscript_springer','manuscript_zh']:
   for ext in ['pdf','png']:shutil.copy2(a.output/f'final_ablation.{ext}',ROOT.parent.parent/directory/'figures/final'/f'final_ablation.{ext}')
 print('Updated module-ablation figure only:',a.output/'final_ablation.png')
if __name__=='__main__':main()
