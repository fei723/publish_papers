"""Plot original robot and pedestrian paths in first fixed held-out examples."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.data/'records.json').read_text());plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42});fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),constrained_layout=True)
    with zipfile.ZipFile(a.zip) as z:
        for ax,cohort,title in zip(axes,['SC3A','SC3B'],['(a) Differential drive','(b) Omnidirectional drive']):
            record=next(r for r in m['records'] if r['split']=='test' and r['cohort']==cohort);name=next(r['zip_member'] for r in m['audit'] if r['session']==record['session'])
            with z.open(name) as f:
                reader=csv.reader(io.TextIOWrapper(f,newline=''))
                for _ in range(16):next(reader)
                columns=next(reader)
            use=['Frame','Time']+[c for c in columns if c.endswith(('Centroid_X','Centroid_Y')) and (c.startswith('Helmet_') or c.startswith('DARKO_Robot '))]
            with z.open(name) as f:d=pd.read_csv(f,header=16,usecols=use).drop_duplicates('Frame')
            d=d[(d.Time>=record['start_s'])&(d.Time<=record['end_s'])].iloc[::10]
            for c in use:
                if c.startswith('Helmet_') and c.endswith('Centroid_X'):
                    y=c[:-1]+'Y';ax.plot(d[c]*.001,d[y]*.001,color='.65',alpha=.65,lw=.8)
            x=d['DARKO_Robot Centroid_X'].to_numpy()*.001;y=d['DARKO_Robot Centroid_Y'].to_numpy()*.001;ax.plot(x,y,color='b',lw=2);ax.scatter(x[0],y[0],color='g',s=24,zorder=4);ax.scatter(x[-1],y[-1],color='tab:orange',marker='s',s=24,zorder=4)
            ax.set(xlabel='X / m',ylabel='Y / m',title=title);ax.set_aspect('equal',adjustable='box');ax.margins(.04);ax.grid(color='.7',ls=':',alpha=.6)
    fig.legend(handles=[Line2D([],[],color='b',lw=2,label='Robot reference'),Line2D([],[],color='.65',label='Pedestrian references'),Line2D([],[],color='g',marker='o',ls='',label='Start'),Line2D([],[],color='tab:orange',marker='s',ls='',label='End')],loc='outside upper center',ncol=4,fontsize=8.5)
    for ext in ['png','pdf']:fig.savefig(a.output/f'robot_dataset_overview.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
