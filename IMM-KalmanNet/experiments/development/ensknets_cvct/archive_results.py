"""Archive finished same-data comparison, including selected expert/fusion weights."""
import argparse,hashlib,json,shutil,time
from pathlib import Path
from common import RUN,HERE,CONFIG,dump


def main():
 p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();started=time.time()
 while not ((RUN/'comparison.json').exists() and (RUN/'status.json').exists() and json.loads((RUN/'status.json').read_text()).get('comparison')=='complete'):
  if (RUN/'status.json').exists():
   s=json.loads((RUN/'status.json').read_text())
   if s['phase']=='completed with failures' or s.get('comparison')=='failed':raise RuntimeError('Comparison failed; archive not created')
  if not a.wait:raise FileNotFoundError('Comparison not complete')
  if time.time()-started>7200:raise TimeoutError('Comparison did not complete')
  time.sleep(5)
 out=HERE/'reports/completed_comparison_20261211';out.mkdir(parents=True,exist_ok=False)
 for name in ['comparison.json','comparison.csv','comparison.png','comparison.pdf','config.json','source.json','status.json']:
  if (RUN/name).exists():shutil.copy2(RUN/name,out/name)
 for seed in CONFIG['seeds']:
  src=RUN/f'seed{seed}';dst=out/src.name;dst.mkdir()
  for name in ['protocol.json','training.json','weights.pt','full_validation.json']:shutil.copy2(src/name,dst/name)
  for i in [0,1]:
   e=dst/f'expert{i}';e.mkdir()
   for name in ['training.json','weights.pt']:shutil.copy2(src/f'expert{i}'/name,e/name)
 results=json.loads((out/'comparison.json').read_text());rows=results['summary'];table='\n'.join(f"| {r['method']} | {r['prefix600_rmse_m_mean']:.4f} ± {r['prefix600_rmse_m_seed_sd']:.4f} | {r['full2500_rmse_m_mean']:.4f} ± {r['full2500_rmse_m_seed_sd']:.4f} |" for r in rows)
 (out/'README.md').write_text(f'''# EnsKNets与两版IMM-KN：同数据开发验证

相同CV/CT训练20条、验证8条，训练种子17/29/41。数值为先逐轨迹计算位置RMSE再平均，排除前2帧，±为三个训练种子标准差。

| 方法 | 前600帧 RMSE / m | 完整2500帧 RMSE / m |
|---|---:|---:|
{table}

EnsKNets为CV/CT两模型适配，不是雷达三模型原设置。原六头使用教师MSE选头，新版和Ens按前600帧位置RMSE选整体；训练目标和总预算不等。Ens使用真实训练模式标签作为辅助监督。这里只是同数据/观测/模型先验/初始化条件的开发对照，不是已完全控制预算的最终测试排名；50条测试未使用。

参数量（总推理网络参数，非速度比）：原六头316028，新版15704，Ens适配973050。正定条件、统计校准、模式语义是不同问题，不用单个位置指标代替全部性质。

完整源配置、同种子数值、训练记录、所选权重和CSV/PNG/PDF均保存。原两版IMM-KN冻结权重保留在各自原始归档，不在这里重复覆盖。该目录只保存本次结果。
''')
 hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
 (out/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n');print(table,flush=True)


if __name__=='__main__':main()
