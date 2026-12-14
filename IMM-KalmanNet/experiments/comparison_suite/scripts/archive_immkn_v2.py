"""Archive the current Mac v2 experiment, without changing training or old results."""
import argparse,hashlib,json,platform,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common import BASE,load
from highd_data import load_highd


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'releases/mac_immkn_v2_20261214');a=p.parse_args();out=a.output.resolve()
    if out.exists():raise FileExistsError('Immutable archive already exists: '+str(out))
    frozen=json.loads((ROOT/'FROZEN_SHA256.json').read_text())
    for name,expected in frozen.items():
        if sha(ROOT/name)!=expected:raise ValueError('Existing frozen asset changed: '+name)
    entries={};checkpoints=[];missing_optional=[]
    def add(source,dest,required=True):
        source=source.resolve()
        if not source.exists():
            if required:raise FileNotFoundError(source)
            missing_optional.append(str(source.relative_to(ROOT)));return
        if not source.is_relative_to((ROOT/'runs').resolve()):raise ValueError('Archive outside expected runs')
        if source.stat().st_size>90*1024**2:raise ValueError('Unexpected large artifact')
        if dest in entries and entries[dest]!=source:raise ValueError('Duplicate artifact destination')
        entries[dest]=source
    for ds in ('cvct','highd','rml','mujoco'):
        for seed in (17,29,41):
            base=ROOT/f'runs/immkn_persist_v1/{ds}/seed_{seed}'
            if ds=='highd':base=base/'ext100'
            ft=base/'ft_all_3000/finetuned.pt'
            data=torch.load(ft,map_location='cpu',weights_only=False)
            init=Path(data['metadata']['base_bundle'])
            if not init.is_absolute():init=ROOT/init
            prefix=f'immkn_v2/{ds}/seed{seed}'
            add(ft,prefix+'/finetuned.pt');add(init,prefix+'/distill.pt')
            add(init.parent/'distill_log.json',prefix+'/distill_log.json')
            add(ft.parent/'finetune_log.json',prefix+'/finetune_log.json')
            add(base/'eval_ft_all_3000/evaluation.json',prefix+'/evaluation.json')
            add(base/'eval_ft_all_3000/example.npz',prefix+'/example.npz',False)
            cov=base/('eval_cov_3000' if ds=='highd' else 'eval_cov_ft_all_3000')/'evaluation.json'
            add(cov,prefix+'/covariance_evaluation.json',False)
            bundle=data['bundle'];weights=[v for e in bundle['entries'].values() for v in e['state'].values()]
            if not all(torch.isfinite(v).all() for v in weights):raise ValueError('Nonfinite selected weights')
            checkpoints.append(dict(dataset=ds,seed=seed,heads=len(bundle['entries']),parameters=sum(v.numel() for v in weights),selected_step=data['metadata']['selected_step'],updates=data['metadata']['updates'],metadata=data['metadata']))
            for method in ('kalmannet','joint_qr'):
                other=ROOT/f'runs/neural_baselines/{method}/{ds}_seed{seed}'
                target=f'baselines/{method}/{ds}/seed{seed}'
                for name in ('weights.pt','training.json'):add(other/name,target+'/'+name)
                add(other/'eval/evaluation.json',target+'/evaluation.json')
                add(other/'eval/example.npz',target+'/example.npz',False)
                add(other/'eval_cov/evaluation.json',target+'/covariance_evaluation.json',False)
        add(ROOT/f'runs/selected/classical/{ds}/evaluation.json',f'classical/{ds}/evaluation.json')
    out.mkdir(parents=True)
    mapping=[]
    for dest,source in sorted(entries.items()):
        target=out/dest;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        mapping.append(dict(original=source.relative_to(ROOT).as_posix(),archived=dest,sha256=sha(target)))
    identity={}
    for ds in ('cvct','rml','mujoco','highd'):
        cases=(False,True) if ds=='highd' else (False,)
        for extended in cases:
            spec,tr,va,te,meta=load_highd(extended=extended) if ds=='highd' else load(ds,BASE)
            key=ds+('_train100' if extended else '_train30' if ds=='highd' else '')
            identity[key]=dict(spec={k:np.asarray(getattr(spec,k)).tolist() for k in ('a','h','q','r','transition','position')},counts=[len(tr),len(va),len(te)],metadata=meta,
                records={name:[dict(id=r['id'],samples=len(r['x']),sha256=hashlib.sha256(np.ascontiguousarray(r['x']).tobytes()).hexdigest()) for r in rows] for name,rows in [('train',tr),('validation',va),('test',te)]})
    code=[]
    for directory in ['candidates/immkn_persist_v1','candidates/immkn_distill_ft_v1','candidates/kalmannet','candidates/joint_qr']:
        code.extend((ROOT/directory).glob('*.py'))
    code += [ROOT/name for name in ['run_candidate.py','run_classical.py','eval_candidate_cov.py','highd_data.py','summarize_cvct_neural.py','make_paper_figures.py','docs/IMMKN_V2_WORKFLOW.md','scripts/run_immkn_v2.sh','scripts/restore_immkn_v2_release.py','scripts/archive_immkn_v2.py']]
    snapshots={}
    for source in code:
        if not source.exists():continue
        relative=source.relative_to(ROOT).as_posix();dest=out/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);snapshots[relative]=sha(source)
    info=dict(parent_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        environment=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__),source_sha256=snapshots,artifacts=mapping,optional_missing=missing_optional,
        limitations='Snapshot of current implementation; budget/augmentation/highD prior issues documented, not silently repaired. runs paths retained for restoration.')
    for filename,data in [('SOURCE_INDEX.json',info),('CHECKPOINTS.json',checkpoints),('DATA_IDENTITY.json',identity)]:
        (out/filename).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (out/'README.md').write_text('''# Mac IMM-KN v2 训练流程与选中产物归档

包含4数据×3种子的最新distill和finetuned权重、训练/评测记录，以及两种神经对照的选中权重和经典原始评测。当前实现的预算/增广/highD先验问题保留并明确记录；本次不更改算法、不重跑训练、不替换已有结果。中文论文草稿未纳入本次实验提交。

流程见source/docs/IMMKN_V2_WORKFLOW.md；SOURCE_INDEX.json保存原路径和SHA256；CHECKPOINTS.json列选模信息；DATA_IDENTITY.json固定标定与数据身份，highD30/100两个先验分别保存。所有复制均为字节一致，权重以CPU方式核验有限。

恢复到runs：`python scripts/restore_immkn_v2_release.py --release releases/mac_immkn_v2_20261214`。相同文件跳过，不同文件拒绝覆盖；不会启动训练。新实验请使用新输出目录。
''')
    manifest={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Archived',len(mapping),'artifacts;',len(checkpoints),'IMMKN checkpoints;',sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'bytes')


if __name__=='__main__':main()
