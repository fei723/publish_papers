# IMM-KN 中文稿

MacTeX 下运行 bash build.sh 即可编译。主文件为 main.tex。PDF 图已经随稿提供。

## 重绘

安装 NumPy、pandas 和 Matplotlib 后运行以下命令。

~~~bash
python3 plotting/signal_flow.py
python3 plotting/repeated.py
bash build.sh
~~~

两套绘图程序分别生成架构图和实验图，同时导出矢量 PDF 与 300 DPI PNG。第二个程序还生成表 3 和表 4。results/repeated 保存逐记录指标、代表轨迹、三种子验证记录及缺测分析。配对区间以轨迹为抽样单位。表 2 使用 results/input_screen.csv 的单种子筛选数据。历史单次验证图不参与当前正文。训练和导出接口见 plotting/experiment/README.md。

CV/CT 和 MuJoCo 的五类对照来自固定基准的已完成测试，神经对照采用种子 17、29、41。NCLT 对照采用七维误差状态适配结果。IMM-KN 的三组训练与放宽下界对照为本轮复跑。表 4 不含零步权重。各网络训练预算不同。
本版增加三种子 NCLT 分支干预。表 4 的补充尺度对照来自 scale_calibration.json，恢复窗统计见 outages.csv。
单步计时数据位于 results/repeated/timing。运行 python3 plotting/latency_table.py 可从原始计时重建表格。计时脚本 plotting/experiment/latency.py 需在原基准工程中运行，使用已训练权重。各方法统一采用 FP64，单模型网络由原 FP32 权重转换。
EnsKNets 的适配说明见 plotting/experiment/README.md。绘制配对图与分布图时按数据集载入 *_ens.csv，独立核验记录保存在 results/repeated/ens_audit.json。
