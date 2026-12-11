"""Archive inputs, checkpoints, results, exact source and third-party provenance."""
import argparse,hashlib,json,shutil,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--tools',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);exp=Path(__file__).resolve().parents[1]
    check=json.loads((a.report/'verification.json').read_text());assert check['method_run_records']==7425 and check['date_disjoint']
    for src,dst in [(a.data,'processed'),(a.runs/'models','models'),(a.runs/'evaluation','evaluation'),(a.report,'report')]:shutil.copytree(src,a.output/dst)
    shutil.copy2(a.runs/'calibration.json',a.output/'calibration.json');shutil.copy2(Path(__file__).with_name('README.txt'),a.output/'README.txt')
    for group in ['thor_magni_robot','thor','revision']:
        for src in (exp/group).iterdir():
            if src.suffix in ['.py','.json','.txt','.sh']:
                dst=a.output/'source'/group/src.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    for name in ['function.py','requirements_revision.txt']:shutil.copy2(exp/name,a.output/'source'/name)
    if (a.runs/'source_before_partition').exists():shutil.copytree(a.runs/'source_before_partition',a.output/'source_before_partition')
    trace=a.output/'execution_trace';trace.mkdir()
    for src in a.runs.iterdir():
        if src.suffix in ['.log','.json']:shutil.copy2(src,trace/src.name)
    third=a.output/'official_tools'
    for src in a.tools.rglob('*.py'):
        if '.git' in src.parts:continue
        dst=third/src.relative_to(a.tools);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    for name in ['LICENSE','README.md','environment.yml']:shutil.copy2(a.tools/name,third/name)
    provenance=dict(official_tools_commit=subprocess.check_output(['git','-C',str(a.tools),'rev-parse','HEAD'],text=True).strip(),base_repo_commit=subprocess.check_output(['git','-C',str(exp),'rev-parse','HEAD'],text=True).strip(),python=sys.version,raw_zip_sha256=json.loads((a.data/'records.json').read_text())['zip_sha256'],notes='Local source is uncommitted adapter experiment; exact sources archived. Original paper and original result figures unchanged. Robot-specific retraining, not zero-shot transfer.')
    (a.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');files=[p for p in a.output.rglob('*') if p.is_file()];hashes={str(p.relative_to(a.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};(a.output/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n');print('Archived',len(hashes),'files at',a.output)
if __name__=='__main__':main()
