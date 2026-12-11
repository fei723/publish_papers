"""Headless Slash physics trajectories; writes a new version, never frozen inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'experiments'));sys.path.insert(0,str(HERE))


def make_plan(rng,duration):
    plan=[];t=0.;previous=-1
    while t<duration:
        length=rng.uniform(2.5,5.)
        choices=[s for s in (0,1,2,3) if s!=previous]
        p=np.array([.5 if s==0 else 1. for s in choices]);p/=p.sum()
        segment=int(rng.choice(choices,p=p))
        velocity=0. if segment==0 else rng.uniform(.4,.9)
        omega=0. if segment in (0,1) else rng.uniform(1.7,2.3)*(1 if segment==2 else -1)
        t=min(t+length,duration);plan.append((t,velocity,omega,segment));previous=segment
    return plan


def run_one(sim,duration,seed):
    from sim_core import DT
    plan=make_plan(np.random.default_rng(seed),duration)
    steps=int(round(duration/DT));stride=int(round(.1/DT));fields=('t','base_x','base_y','yaw','yaw_rate','vel_cmd','yaw_cmd','seg')
    values={k:[] for k in fields};sim.reset();at=0
    for i in range(steps):
        t=i*DT
        while at<len(plan)-1 and t>=plan[at][0]:at+=1
        _,v,w,segment=plan[at];sim.target_vel=v;sim.target_yaw_rate=w;sim.step()
        if i%stride==0:
            q=sim.d.qpos[3:7];qw,qx,qy,qz=q
            row=(t,sim.d.xpos[sim._base][0],sim.d.xpos[sim._base][1],np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)),sim.d.qvel[5],v,w,segment)
            for key,value in zip(fields,row):values[key].append(value)
    return {k:np.array(v) for k,v in values.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--counts',type=int,nargs=3,default=[30,6,30],metavar=('TRAIN','VALIDATION','TEST'))
    p.add_argument('--duration',type=float,default=40.);a=p.parse_args()
    if min(a.counts)<1 or a.duration<.2:p.error('positive counts; duration>=.2s required')
    a.output.mkdir(parents=True,exist_ok=False)
    from sim_core import SlashSim,DT
    with tempfile.TemporaryDirectory(prefix='slash_sim_assets_') as directory:
        root=Path(directory)
        with zipfile.ZipFile(HERE/'assets.zip') as z:
            for name in z.namelist():
                if not (root/name).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe asset path')
            z.extractall(root)
        sim=SlashSim(render=False,xml=str(root/'assets/mjcf/scene_flat.xml'))
        for split,count,seed0 in zip(('train','validation','test'),a.counts,(100,500,1000)):
            records=[run_one(sim,a.duration,seed0+i) for i in range(count)]
            np.savez_compressed(a.output/f'planar_{split}.npz',**{k:np.stack([r[k] for r in records]) for k in records[0]})
            print(split,count,'complete',flush=True)
    config=dict(dt_simulation=DT,dt_output=.1,duration_s=a.duration,counts=a.counts,seeds=[100,500,1000],source=json.loads((HERE/'SOURCE.json').read_text()),
        warning='New simulator snapshot generation; frozen benchmark arrays are separate and are not overwritten or assumed bit-identical')
    (a.output/'generation.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__':main()
