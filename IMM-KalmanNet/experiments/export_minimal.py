"""Export a runnable four-task subset without raw archives, weights or Git history."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--include-full-robot',action='store_true');a=p.parse_args();a.output=a.output.resolve()
    if a.output.is_relative_to(ROOT):p.error('Export outside experiments to avoid recursive copies')
    a.output.mkdir(parents=True,exist_ok=False)
    def copy(relative):
        src=ROOT/relative;dst=a.output/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    suite='comparison_suite/'
    files=['converged_training.py','suite_paths.py','core_matrix.py','core_batch.py','core_check.py','core_summary.py','configs/core_matrix.json','adapters/official.py','baselines/ensknets.py','candidates/structured_imm/model.py','docs/CORE_EXPERIMENTS.md','SOURCES.json']
    files += [p.relative_to(ROOT/'comparison_suite').as_posix() for p in (ROOT/'comparison_suite/tasks/core_matrix').glob('*.py')]
    files += ['vendor/KalmanNet_TSP/KNet/KalmanNet_nn.py','vendor/KalmanNet_TSP/README.md','vendor/Split-KalmanNet/GSSFiltering/dnn.py','vendor/Split-KalmanNet/config.ini','vendor/Split-KalmanNet/README.md']
    for name in files:copy(suite+name)
    copy('reproductions/mari_snidaro_2026/model.py')
    copy('datasets/tools/verify_core.py');copy('datasets/tools/extract_magni_robots.py')
    for folder in ['datasets/core_v1','datasets/thor_magni_robot_v1/benchmark','simulations/slash']:
        for src in sorted((ROOT/folder).rglob('*')):
            if src.is_file() and '__pycache__' not in src.parts:copy(src.relative_to(ROOT).as_posix())
    if a.include_full_robot:
        for src in sorted((ROOT/'datasets/thor_magni_robot_v1').rglob('*')):
            if src.is_file() and 'benchmark' not in src.relative_to(ROOT/'datasets/thor_magni_robot_v1').parts:copy(src.relative_to(ROOT).as_posix())
    launcher='''"""Minimal benchmark entry; paths are relative to comparison_suite."""
import os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
entries={'core':'core_matrix.py','core-batch':'core_batch.py','core-check':'core_check.py','core-summary':'core_summary.py'}
if len(sys.argv)<2:raise SystemExit('Use: benchmark.py check | core | core-batch | core-check | core-summary')
command=sys.argv[1]
if command=='check':
 import hashlib,json
 records=json.loads((root/'SHA256.json').read_text())
 for name,expected in records.items():
  path=(root/name).resolve()
  if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(name)
 print('Verified minimal bundle:',len(records),'files')
else:
 if command not in entries:raise SystemExit('Unknown minimal command: '+command)
 environment={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
 raise SystemExit(subprocess.call([sys.executable,entries[command],*sys.argv[2:]],cwd=root/'comparison_suite',env=environment))
'''
    (a.output/'benchmark.py').write_text(launcher)
    (a.output/'requirements.txt').write_text('numpy>=1.26\ntorch>=2.3\n# Optional: mujoco>=3.3 for new physics trajectories; pandas>=2 for original ZIP extraction\n')
    (a.output/'.gitignore').write_text('__pycache__/\n*.py[cod]\n.venv/\ncomparison_suite/runs/\n')
    (a.output/'README.md').write_text('''# IMM-KN 四任务最小运行包

包含CV/CT生成器、THÖR-MAGNI机器人实验片段、Slash冻结轨迹、NCLT GPS/RTK配对输入、六类baseline及结构化IMM-KN、无头Slash仿真生成代码。无原始ZIP、raw .pt、历史权重/报告/缓存或Git历史。完整机器人100Hz录制为导出的可选项。

```bash
python -m pip install -r requirements.txt
python benchmark.py check
python datasets/tools/verify_core.py
python benchmark.py core audit --output /tmp/core_audit.json
python benchmark.py core-check --output /tmp/core_setup --device cpu
python benchmark.py core-batch --stage train --output runs/core_v1 --device cuda
```

正式训练/验证/测试命令见comparison_suite/docs/CORE_EXPERIMENTS.md。生成新的Slash轨迹前另装mujoco，然后运行`python simulations/slash/generate.py --output /tmp/new_slash --counts 1 1 1 --duration 2`。新仿真版本不冒充历史输入的逐位重生成。原图风格/论文不在该包中改动。上游代码来源及独立复现说明保留；见SOURCE文件。
''')
    manifest={p.relative_to(a.output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.output.rglob('*')) if p.is_file()}
    (a.output/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Exported',len(manifest),'files;',sum(p.stat().st_size for p in a.output.rglob('*') if p.is_file()),'bytes;',a.output)


if __name__=='__main__':main()
