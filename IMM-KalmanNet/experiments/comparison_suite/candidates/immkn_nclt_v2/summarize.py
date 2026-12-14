"""Summarize saved per-date outputs and local outage errors without rerunning filters."""
import argparse,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();rows=[]
    for folder in sorted(a.output.glob('*/*')):
        path=folder/'evaluation.json'
        if not path.exists():continue
        result=json.loads(path.read_text());condition=folder.parent.name;method=folder.name.replace('_',' ')
        for i,row in enumerate(result['rows']):
            r=dict(condition=condition,method=method,**row)
            f=folder/f'example_{i}.npz'
            if f.exists():
                with np.load(f) as z:
                    error=np.linalg.norm(z['estimate'][:,:2]-z['truth'][:,:2],axis=-1)
                    r['valid_measurement_fraction']=float(np.isfinite(z['observations']).all(-1).mean())
                    if condition=='gps_outage20':
                        begin=max(2,int(.5*len(error)));end=min(begin+20,len(error));r.update(outage_start_s=begin,outage_end_s=end,error_before_outage_m=float(error[begin-1]),outage_peak_error_m=float(error[begin:end].max()),error_at_outage_end_m=float(error[end-1]))
                        valid=np.flatnonzero(np.isfinite(z['observations'][end:]).all(-1))+end
                        if len(valid):r.update(first_post_outage_fix_s=int(valid[0]),error_after_first_fix_m=float(error[valid[0]]))
            rows.append(r)
    (a.output/'per_date_diagnostics.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    lines=['# NCLT v2 快速验证：逐日期诊断','','这是seed17小预算探索结果，未完成六方法三种子正式对照。原始数据包含真实GPS缺测；参考为数据提供的SLAM-based ground_truth。','','| 条件 | 方法 | 日期 | 位置RMSE / m | 峰值误差 / m |','|---|---|---|---:|---:|']
    for r in rows:
        if r.get('failure'):lines.append(f'| {r["condition"]} | {r["method"]} | {r["date"]} | FAILED | — |')
        else:lines.append(f'| {r["condition"]} | {r["method"]} | {r["date"]} | {r["rmse_position_m"]:.3f} | {r["peak_position_m"]:.3f} |')
    lines += ['','缺测窗口局部误差与恢复首帧诊断见`per_date_diagnostics.json`；全程RMSE不能单独说明缺测阶段表现。','', '![测试轨迹](nclt_trajectories.png)','','![训练记录](nclt_training.png)']
    (a.output/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
    print('Wrote',len(rows),'per-date diagnostics')

if __name__=='__main__':main()
