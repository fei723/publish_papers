"""Render completed validation-only IMM-KN diagnostic interventions."""
import csv,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_training import style,grid,save

HERE=Path(__file__).resolve().parent
ROOT=HERE/'reports/covariance_diagnosis_20261211'


def main():
    s=json.loads((ROOT/'summary.json').read_text())
    assert (ROOT/'COMPLETE').exists() and len(s['rows'])==27
    original=json.loads((HERE.parents[1]/'comparison_suite/runs/exp1_cvct_development_20261211/validation_original.json').read_text())
    checks=[]
    for seed in [17,29,41]:
        for mask,method in [('analytic','Calibrated_IMM'),('QPS','Cov_only')]:
            val=next(r['rmse_m'] for r in s['rows'] if r['seed']==seed and r['heads']==mask and r['guard'] is None)
            expected=next(r['validation_rmse_m'] for r in original['rows'] if r['seed']==seed and r['method']==method)
            assert abs(val-expected)<1e-8,(seed,mask,val,expected)
            checks.append(dict(seed=seed,heads=mask,absolute_difference=abs(val-expected)))
    style();masks=['analytic','Q','P','S','QP','QS','PS','QPS'];agg=[]
    for mask in masks:
        vals=[r['rmse_m'] for r in s['rows'] if r['heads']==mask and r['guard'] is None]
        agg.append(dict(heads=mask,mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)),values=vals))
    fig,ax=plt.subplots(figsize=(10,4.3),constrained_layout=True)
    for i,r in enumerate(agg):
        color='#9CA3AF' if i==0 else '#C84B31' if r['heads'] in ['P','PS'] else '#0F4C81' if r['heads']=='QPS' else '#0D9488'
        ax.bar(i,r['mean'],width=.58,color=color,alpha=.85)
        if i:
            ax.errorbar(i,r['mean'],yerr=r['sd'],color='#374151',capsize=3,linewidth=1)
            ax.scatter(i+np.linspace(-.14,.14,3),r['values'],s=22,facecolor='white',edgecolor='#374151',zorder=4)
        ax.text(i,max(r['values'])+.25,f"{r['mean']:.2f}",ha='center',fontsize=8.5)
    ax.axhline(agg[0]['mean'],color='#6B7280',linestyle='--',linewidth=1)
    ax.set_xticks(range(8),['解析 IMM','仅启用 Q','仅启用 P','仅启用 S','启用 Q+P','启用 Q+S','启用 P+S','启用 Q+P+S'])
    ax.set_ylim(0,15);ax.set_ylabel('验证位置 RMSE / m');grid(ax)
    ax.set_title('冻结权重的分支替换诊断 · 三种子 × 8 条验证轨迹 × 前 600 帧')
    fig.supxlabel('未启用的分支恢复解析递推；μ 保持固定转移矩阵；误差棒为种子标准差',fontsize=8.5)
    save(fig,ROOT,'01_component_interventions')
    gains=json.loads((ROOT/'gain_teacher_audit.json').read_text())['rows']
    fig,axes=plt.subplots(1,2,figsize=(9.7,3.9),constrained_layout=True)
    labels=[f"{r['seed']} / P{r['branch']}" for r in gains]
    for ax,key,ylabel,title in [(axes[0],'relative_gain_frobenius','增益相对 Frobenius 误差 / %','矩阵误差如何改变滤波增益'),
        (axes[1],'instantaneous_position_update_difference_rms','单步位置校正差异 RMS / m','同一新息下的位置校正差异')]:
        values=[r[key]*100 if key=='relative_gain_frobenius' else r[key] for r in gains]
        ax.bar(range(6),values,color=['#0F4C81','#0D9488']*3,width=.65)
        for i,v in enumerate(values):ax.text(i,v+.02*max(values),f'{v:.2f}',ha='center',fontsize=8)
        ax.set_xticks(range(6),labels,rotation=25);ax.set_ylim(0,max(values)*1.2)
        ax.set_xlabel('训练种子 / P 分支');ax.set_ylabel(ylabel);ax.set_title(title);grid(ax)
    fig.suptitle('教师输入审计：只替换 P，保持同一教师 R 和新息 · 不作为在线推理结果',fontsize=10.5)
    save(fig,ROOT,'02_gain_sensitivity')
    with (ROOT/'component_summary.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['heads','seed17','seed29','seed41','mean_rmse_m','seed_sd_m'])
        for r in agg:w.writerow([r['heads'],*r['values'],r['mean'],r['sd']])
    floor=[]
    for seed in [17,29,41]:
        plain=next(r['rmse_m'] for r in s['rows'] if r['seed']==seed and r['heads']=='QPS' and r['guard'] is None)
        guarded=next(r['rmse_m'] for r in s['rows'] if r['seed']==seed and r['guard']=='r_floor')
        floor.append(dict(seed=seed,plain_rmse=plain,r_floor_rmse=guarded,absolute_difference=abs(plain-guarded)))
    table='\n'.join(f"| {r['heads']} | {r['mean']:.4f} | {r['sd']:.4f} |" for r in agg)
    report=rf'''# IMM-KN 滤波性能诊断（2026-12-11）

## 结论

当前最明确的下降来源是 **P 预测分支直接替换解析递推**；Q 分支也未提供稳定收益；S 分支不是本次退化的主要来源。内部目标的 MSE 下降，不足以证明卡尔曼增益及闭环状态估计更准确。现有证据不支持简单地全量加轮数或归咎于数据同步、GPU、R 正定裁剪或严重输入分布外。

## 证据一：保持权重不变，逐项恢复解析计算

三种训练种子 17/29/41；同一 8 条验证轨迹，每条取前 600 帧，排除头两帧。未读取测试集，不进行新训练。Q/P/S 八种组合共 192 次轨迹运行；R 下限干预另有 24 次，共 216 次。所有组合固定解析转移矩阵，不启用 μ 网络，消除混合量变化的混杂。禁用的 P 用 $A_jP^0_jA_j^T+Q$，禁用的 S 用 $HP^-_jH^T+R$。

| 启用的学习分支 | 平均位置 RMSE / m | 种子标准差 / m |
|---|---:|---:|
{table}

`analytic` 与原标定 IMM 的验证值逐种子一致；`QPS` 与原 Cov-only 一致，绝对误差 < 1e-8。此校验确保诊断包装未无意改变滤波链路。这是同一权重的**干预定位**，不是各组合重新训练后的正式消融比较；不能据此宣称某分支在所有任务上无效。

## 证据二：P 的小矩阵损失不等于小增益误差

原 P 网络回归矩阵所有元素的归一化 MSE，输出后再对称化、截断特征值。线上完整 QPS 中，P 两分支需要正定性投影的比例约 1.4%–6.3%（按种子及分支统计）。这说明原始输出不天然满足协方差条件；投影只确保可计算，不能恢复正确交叉项与增益。

在教师输入上，仅把教师 P 换成同一网络预测 P，保持教师 R 和新息不变，卡尔曼增益相对 Frobenius 误差为 **6.7%–10.1%**；由此产生的单步位置校正差异 RMS 为 **0.50–0.79 m**。这是同一教师状态条件下的局部敏感性，不是额外的在线定位误差，也不能直接乘时间当累计漂移。

$K=P^-H^T(HP^-H^T+R)^{{-1}}$；因此损失 $\|\hat P-P\|_F^2$ 与最终的状态损失并非同一目标。位置—速度交叉块相对 Frobenius 误差在教师输入审计中约 15.5%–17.3%，应关注其对速度校正的作用，不能仅看总矩阵 MSE。

## 证据三：排除两个常见解释

- 本轮完整 QPS 的 S 与残差 $\hat S-H\hat PH^T$ 都未触发下限 1e-8 的正定投影；将 R 的白化特征值下限提高至名义 R 的 0.25 倍，结果变化只有约 1e-8 m。因此，**这组实验的主要下降不是 R 被裁成接近零**。该诊断下限仅用于排查，没有修改实际滤波器。
- QPS 中 P/S 在线输入超过训练均值 5 个标准差的特征元素比例很低（约 0.001%–0.019%）。有递推输入变化，但未发现大面积严重分布外；不能把一般的 exposure bias 当成本轮已确认主因。

## 为什么训练目标可能与任务脱节

1. **解析关系被近似网络覆盖。** 已知混合协方差及 Q 时，$P^-_j=A_jP^0_jA_j^T+Q$ 可精确计算。当前却让独立网络重新回归它，引入近似误差；S 的回归损失并不约束其与当前 P 的耦合一致性。
2. **教师信息与在线估计条件不同。** Q 标签由整条轨迹的离线参考残差统计生成；线上 Q 输入来自带噪滤波状态差。教师使用每条轨迹的注入 R，线上没有该值。训练时这么生成监督是允许的，但不意味着能逐时精确恢复这些参数；应检验其对最终估计是否有收益。
3. **独立选头没有优化组合状态误差。** 六个头各自按教师 MSE 选检查点，完整滤波状态 RMSE没有参与选头，也没有联合闭环训练。头部 loss 好看与组合效果好不是等价命题。
4. **μ 的教师是固定先验关系。** 本轮训练标签为 $d_{{ij}}=u_i\Pi_{{ij}}$，网络输入仅 $u$；它主要拟合固定转移矩阵下的解析映射，而不是用真实切换标签学习未来运动意图。此前 Mixing-only 与标定 IMM 几乎重合，也符合这一信息边界。

## 下一步建议（当前尚未实施）

保留“网络学习滤波内部参数”的主路线。优先保留解析 P 传播，让网络学习受约束的 Q/R 或相对解析协方差的小残差，避免直接覆盖完整 P。对协方差使用 Cholesky/正标量结构以满足正定性与耦合关系；再采用递推状态损失作主要目标、教师目标作辅助，按同一验证位置 RMSE 选择整体权重。先用三种子开发验证决定是否保留改动，再冻结方案跑测试。

不建议当前就把所有网络盲目从头重训，也不能把仅学习 S 的 0.013 m 改善视为显著性能优势。本文稿、原冻结实现及原始结果均未修改。

## 文件与复现

- `diagnose_covariance.py`：冻结权重干预、正定修正/特征分布审计，输出目录必须是新的，避免覆盖。
- `audit_gain_teacher.py`：教师输入下的增益敏感性审计。
- `report_covariance_diagnosis.py`：根据已完成诊断绘图与一致性校验。
- 本目录含 300 DPI PNG、矢量 PDF、分支表 CSV、逐轨迹 JSON；来源缓存和权重 SHA256 在 summary.json。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python IMM-KalmanNet/experiments/development/exp1/diagnose_covariance.py --output /tmp/immkn_cov_diagnosis_new
.venv/bin/python IMM-KalmanNet/experiments/development/exp1/audit_gain_teacher.py
.venv/bin/python IMM-KalmanNet/experiments/development/exp1/report_covariance_diagnosis.py
```

绘图/增益审计默认针对本次归档目录；新一轮诊断应同时调整这两个脚本中的目录，避免误混不同批次。
'''
    (ROOT/'DIAGNOSIS.md').write_text(report)
    script_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'diagnose_covariance.py', HERE/'audit_gain_teacher.py', Path(__file__).resolve()]}
    check=dict(script_sha256=script_sha,analytic_and_QPS_reproduction=checks,r_floor_intervention=floor,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE).decode().strip(),
               torch_inference='CPU FP32 scalar rollout, numpy double covariance',test_evaluated=False)
    (ROOT/'checks.json').write_text(json.dumps(check,indent=2)+'\n')
    sha={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='SHA256.json'}
    (ROOT/'SHA256.json').write_text(json.dumps(sha,indent=2)+'\n')
    print(table)


if __name__=='__main__':main()
