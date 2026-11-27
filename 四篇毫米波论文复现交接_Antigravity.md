# 四篇毫米波论文复现交接

交接对象为 Antigravity。整理日期为 2026-11-25。项目主目录是 [E:/DeskTop/毫米波三维重建复现](<E:/DeskTop/毫米波三维重建复现/>)。文中本地链接均指向 Windows 文件系统。服务器路径单列，登录后可访问。代码、原始数据、逐次报告、权重以及可视化仍保存在各自目录，可从下方目录链接继续定位。

## 1. 从这里接手

| 论文 | 已完成的最强证据 | 当前边界 |
| --- | --- | --- |
| mmNorm | 官方代码和 MITO 公开原始 ADC，完成 3 个物体共 5 组重建。3 个 NLOS 试验用同一参考比较 mmNorm 和两条本地基线 | 论文 Fig. 12 的 116 次总体统计及作者两条基线的完整原始配置仍待核对 |
| GeRaF 1.0 | RF-only 合成偏心球可重建。MITO 糖盒真实 ADC 已接通匹配滤波、短训、网格导出和评分 | 真实替代输入仅一个 LOS 平面孔径，网格恢复对采样、初始化和深度敏感。原论文真实实验数据未在官方仓库找到下载入口 |
| GeRaF 2.0 | RTX 5090 跑通 NeuS → RF Stage 1 → RF Stage 2。合成外表面消融、51 项批量和内球诊断均已有结果 | 当前 RF 训练在已跑过的合成设置下未重建出独立内球，官方真实隐藏物体实验及论文尺度配置尚未完成验证 |
| WiP | 已定位原文、方法、模拟实验及 mmNorm 可复用接口 | 当前未找到作者发布的独立实现、模拟数据或结果文件，本地也没有独立 WiP 运行或评分 |

优先读 [mmNorm 完整复现报告](<E:/DeskTop/mmNorm_复现实验完整报告.pdf>)、[GeRaF 复现与评估小结](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/复现与评估小结.md>) 和 [论文设置与当前实验差异表](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/复现收尾汇总/原文与当前实验条件.csv>)。如果接手后要重跑，先核对现有同名输出和服务器日志，已有脚本的部分入口会覆盖中间结果。

## 2. 四篇论文的本地保存路径

| 论文 | 英文原文 | 补充材料或双语版 |
| --- | --- | --- |
| GeRaF 1.0，NeurIPS 2025，*GeRaF: Neural Geometry Reconstruction from Radio Frequency Signals* | [英文 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Lu 等 - GeRaF Neural Geometry Reconstruction from Radio Frequency Signals.pdf>) | [双语 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Lu 等 - GeRaF Neural Geometry Reconstruction from Radio Frequency Signals.no_watermark.zh-CN.LR_dual.pdf>) |
| GeRaF 2.0，CVPR 2026，*Seeing through boxes: Non-Line-of-Sight 3D Reconstruction from Radar Signals* | [英文 PDF](<E:/DeskTop/papers/毫米波与其他模态融合/Lu_2026_CVPR_GeRaF2/Lu_2026_CVPR_GeRaF2.pdf>) | [官方补充材料](<E:/DeskTop/papers/毫米波与其他模态融合/Lu_2026_CVPR_GeRaF2/Lu_2026_CVPR_GeRaF2_SI1.pdf>)、[双语 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Lu_2026_CVPR_GeRaF2.no_watermark.zh-CN.LR_dual.pdf>) |
| mmNorm，ACM MobiSys 2025，*Non-Line-of-Sight 3D Object Reconstruction via mmWave Surface Normal Estimation* | [英文 PDF](<E:/DeskTop/papers/雷达3D建模/3711875.3729138.pdf>) | [双语 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Dodds 等 - 2025 - Non-Line-of-Sight 3D Object Reconstruction via mmWave Surface Normal Estimation.no_watermark.zh-CN.LR_dual.pdf>) |
| WiP，ACM MobiCom 2026，*WiP: Super-Resolution mmWave Normal Estimation* | [英文 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Dodds 等 - 2026 - WiP Super-Resolution mmWave Normal Estimation.pdf>) | [双语 PDF](<E:/DeskTop/zotero-pdf2zh/server/translated/Dodds 等 - 2026 - WiP Super-Resolution mmWave Normal Estimation.no_watermark.zh-CN.LR_dual.pdf>) |

英文原文已按 PDF 首页核对。部分英文 PDF 保存于 `translated` 目录。线上出处见 [GeRaF 1.0 作者论文页](https://papers.nips.cc/paper_files/paper/2025/hash/8766fbc68e1ed1cdef712ce273e0a363-Abstract-Conference.html)、[GeRaF 2.0 论文页](https://arxiv.org/abs/2605.29098)、[mmNorm ACM](https://doi.org/10.1145/3711875.3729138) 和 [WiP ACM](https://doi.org/10.1145/3795866.3844760)。

## 3. mmNorm

### 已完成工作与结果

在 RTX 5090 上对官方实测数据走完三阶段。输入为 77 GHz 雷达原始 ADC 与机器人采集记录，输出为重建 PLY。无遮挡与遮挡分别输入各自的雷达采集。用于独立评分的光学参考单独构建。杯子只执行了遮挡雷达重建，无遮挡 RGB-D 用于构建评估参考。

原始 ADC 和位姿 → 相干成像及表面法向估计 `mmwave_normal_estimation.py` → RSDF `sdf.py` → 等值面优化 `isosurface_optimization.py` → `reproduced.ply` → 几何对照和评分。官方源码入口与原脚本在 [mmNorm 仓库](<E:/DeskTop/毫米波三维重建复现/mmNorm>)，外层运行脚本和评估脚本见下表。

| 物体与 MITO Exp 2 姿态 | 条件 | ADC 文件 | 重建点数 | 光学参考形状 F-score@15 mm | 未校正点误差中位数 |
| --- | --- | ---: | ---: | ---: | ---: |
| `031_spoon / 180_180_180` | LOS | 115 | 4,972 | 0.9224 | 8.255 mm |
| `031_spoon / 180_180_180` | NLOS | 116 | 4,555 | 0.9270 | 8.354 mm |
| `004_sugar_box / 0_0_0` | LOS | 115 | 32,126 | 0.9980 | 1.388 mm |
| `004_sugar_box / 0_0_0` | NLOS | 115 | 31,782 | 0.9980 | 1.562 mm |
| `025_mug / 90_180_230` | NLOS | 116 | 10,172 | 0.9502 | 1.355 mm |

形状一列采用本地评估的 P80 竖直补偿。勺子的光学参考为 RGB-D 与 YCB 几何配准得到的近似参考。杯子的光学参考共 6,956 点，未校正误差 P90 约 5.129 mm。四组早期结果见 [前四组 CSV](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/复现收尾汇总/mmnorm_four_cases.csv>)，杯子结果见 [杯子评分 JSON](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/025_mug/scores_nlos.json>)，位置偏差及评分定义见 [指标核对](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/复现收尾汇总/mmnorm_metric_audit.json>)。

勺子还与作者发布的雷达重建点云做了同源一致性检查。两组 F-score@15 mm 均为 1.0。LOS 两方向平均距离为 0。NLOS 为 4,555 点对 4,899 点，两方向平均距离约 1.381 mm 和 1.448 mm。这项检查的参考对象是作者发布的雷达重建，独立评估的参考对象是光学几何。结果分别见 [LOS 比较](<E:/DeskTop/毫米波三维重建复现/results/los/comparison.json>)、[NLOS 比较](<E:/DeskTop/毫米波三维重建复现/results/nlos/comparison.json>)。

本地重建的两条基线使用了同一组 NLOS 试验与对应的光学参考。SAR 反投影使用阈值生成点云，频率干涉基线使用 8 个子带。本地结果可以做同样本对照。原文基线的雷达配置、阈值、裁剪、对齐、后处理与 116 次试验清单仍需逐项对照，才适合与 Fig. 12 的总体数字直接比较。

| 三种方法的 F-score@15 mm | mmNorm | SAR 反投影 | 频率干涉 |
| --- | ---: | ---: | ---: |
| 勺子 NLOS | 0.9270 | 0.3952 | 0.4680 |
| 糖盒 NLOS | 0.9980 | 0.8211 | 0.8540 |
| 杯子 NLOS | 0.9502 | 0.6822 | 0.6236 |

### 本地文件

| 用途 | 路径与内容 |
| --- | --- |
| 官方源码、采集目录 | [mmNorm](<E:/DeskTop/毫米波三维重建复现/mmNorm>)，Git 基线 `db0db5ece51e10ea8e670e3f1629c8df66f71919`。[官方仓库](https://github.com/signalkinetics/mmNorm) |
| 公开样本与试验目录 | [sample_data](<E:/DeskTop/毫米波三维重建复现/mmNorm/sample_data>)、[原始下载 ZIP](<E:/DeskTop/毫米波三维重建复现/_downloads/sample_data.zip>)、[experiments.csv](<E:/DeskTop/毫米波三维重建复现/mmNorm/experiments.csv>)、[objects.csv](<E:/DeskTop/毫米波三维重建复现/mmNorm/objects.csv>)、[本地清单](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/mmnorm_trial_inventory.json>)、[杯子源文件清单](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/025_mug_source_manifest.json>)。样本内层目录使用 `物体/robot_collected/姿态/exp2/{los,nlos}` |
| 三个重建入口 | [mmnorm_spoon.sh](<E:/DeskTop/毫米波三维重建复现/mmnorm_spoon.sh>)、[mmnorm_sugar_box.sh](<E:/DeskTop/毫米波三维重建复现/mmnorm_sugar_box.sh>)、[mmnorm_mug.sh](<E:/DeskTop/毫米波三维重建复现/mmnorm_mug.sh>)、[服务器操作记录](<E:/DeskTop/毫米波三维重建复现/mmNorm_今晚服务器复现流程.md>) |
| 打包脚本 | [勺子](<E:/DeskTop/毫米波三维重建复现/pack_mmnorm.ps1>)、[糖盒](<E:/DeskTop/毫米波三维重建复现/pack_mmnorm_sugar_box.ps1>)、[杯子](<E:/DeskTop/毫米波三维重建复现/pack_mmnorm_mug.ps1>) |
| 实际上传包与校验 | [勺子及代码](<E:/DeskTop/毫米波三维重建复现/mmNorm_上传包>)、[糖盒](<E:/DeskTop/毫米波三维重建复现/mmNorm_sugar_box_upload>)、[杯子](<E:/DeskTop/毫米波三维重建复现/mmNorm_mug_upload>)。各目录含对应的 TAR、SHA-256 文件及运行入口 |
| 重建与官方点云 | [勺子 LOS](<E:/DeskTop/毫米波三维重建复现/results/los>)、[勺子 NLOS](<E:/DeskTop/毫米波三维重建复现/results/nlos>)、[糖盒两组](<E:/DeskTop/毫米波三维重建复现/results/sugar_box>)、[杯子 NLOS](<E:/DeskTop/毫米波三维重建复现/results/mug/nlos>)。各条件目录的 `reproduced.ply` 是本次重建。勺子另存 `official.ply` |
| 真值建设、评分和评估环境 | [评估目录](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估>)、[本地评估 Python](<E:/DeskTop/毫米波三维重建复现/_tools/mmnorm-eval-venv/Scripts/python.exe>)。[勺子评估](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/evaluate_spoon.py>)、[糖盒建参考](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/build_sugar_box_reference.py>)、[糖盒评估](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/evaluate_sugar_box.py>)、[杯子建参考](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/build_mug_reference.py>)、[杯子评估](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/evaluate_mug.py>) |
| 具体参考和评分文件 | [勺子参考](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/spoon_optical_ycb_reference.ply>)、[YCB 原始网格](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/031_spoon_google_16k.stl>)、[勺子评分](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/scores.json>)、[糖盒参考](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/004_sugar_box/sugar_box_optical_reference.ply>)、[糖盒评分](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/004_sugar_box/scores.json>)、[杯子参考](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/025_mug/mug_optical_reference.ply>)、[杯子评分](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/025_mug/scores_nlos.json>) |
| 基线代码 | [SAR 导出](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/export_mmnorm_sar.py>)、[SAR 阈值与评估](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/evaluate_sar_threshold.py>)、[频率干涉运行](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/run_frequency_interferometry.py>)、[频率干涉评估](<E:/DeskTop/毫米波三维重建复现/mmNorm_真值评估/evaluate_frequency_interferometry.py>) |
| 基线产物和图表 | [结果总目录](<E:/DeskTop/毫米波三维重建复现/results/baselines>)、[子带合成 NPZ](<E:/DeskTop/毫米波三维重建复现/results/baselines/interferometric>)、[勺子三方法 JSON](<E:/DeskTop/毫米波三维重建复现/results/baselines/spoon/three_methods.json>)、[糖盒三方法 JSON](<E:/DeskTop/毫米波三维重建复现/results/baselines/sugar_box/three_methods.json>)、[杯子三方法 JSON](<E:/DeskTop/毫米波三维重建复现/results/baselines/mug/three_methods.json>)、[三方法对照 PDF](<E:/DeskTop/毫米波三维重建复现/results/baselines/three_methods_comparison.pdf>)。总目录内的 `{spoon,sugar_box,mug}_sar.npz` 保存完整 SAR 导出，各对象目录也有比较用点云 |

### 跑过的问题和恢复位置

- 勺子最初服务器缺 `spoon-los.tar.sha256`，后来补齐，LOS 校验和运行均有成功日志。SHA 文件与 TAR 应放在服务器项目的 `incoming/`，文件名应与脚本预期一致。
- 安装依赖曾遇到 PyPI 下载超时，记录中使用过 `PIP_DEFAULT_TIMEOUT=60` 和清华镜像。加载雷达 CUDA/PyTorch 扩展遇到 `libc10.so`，初始化时先 `import torch`。已见到 `Environment ready` 以及重建成功。PyTorch 张量构造弃用提醒曾出现在成功运行中。
- 阶段内长期静默。杯子 NLOS 成像约 27 分钟，RSDF 约 4 分钟，等值面优化约 117 分钟。GPU 短时利用率、CUDA 线程退出提示与实验整体结束是不同信号。以日志后续阶段和最终 PLY 落盘判断。
- 连接重置发生在历史 SSH 会话，tmux 保留过服务器任务。服务器项目下 `logs/` 保存阶段日志。勺子脚本支持 `prepare`、`unpack {los|nlos}`、`run {los|nlos} [normals|sdf|opt]`，另有 `fallback` 入口使用作者中间 SDF。用于正式汇报的五组使用前述完整链路。糖盒入口为 `bash mmnorm_sugar_box.sh all`，杯子入口为 `bash mmnorm_mug.sh`。需要指定 `CUDA_VISIBLE_DEVICES`。
- 如果目标是 Fig. 12，先用公开试验清单与图注恢复有效试验集合，再确认光学参考生成、竖直补偿、点采样和两条基线的参数，并把同一个评估版本应用到全部样本。

## 4. GeRaF 共用代码与环境

两版代码共用 [GeRaF-SENS 本地工作树](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS>)，官方仓库 [VictorLlu/GeRaF-SENS](https://github.com/VictorLlu/GeRaF-SENS)，本地 Git 基线 `0f86c62bc07dc8749c1f5e72550f6a421b171b32`。工作树有本地 CUDA、匹配滤波、渲染、训练入口、配置修改和新实验脚本。交接时应直接沿用这一份工作树，或先保存改动再迁移。部署前由 `git status --short` 与 `git diff` 查看实际状态。

- [配置](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/configs>)、[官方训练与评估及本地实验入口](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools>)、[README](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/README.md>)、[数据准备](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/docs/PrepareData.md>)、[安装](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/docs/installation.md>)、[工作站验证](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/docs/工作站验证.md>)、[雷达网格实验](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/docs/雷达网格实验.md>)。
- Blackwell 安装入口 [setup_blackwell.sh](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/setup_blackwell.sh>)。工作站以 Python 3.11、PyTorch 2.9.1+cu128、CUDA Toolkit 12.8、`sm_120` 编译 RFSignalTracer 和 RFMatchedFilter。`nvidia-smi` 显示的 13.2 是驱动报告的 CUDA 版本上限。Windows 本地小规模运行使用 RTX 3050，对应辅助环境见 [geraf-local-cuda](<E:/DeskTop/毫米波三维重建复现/_tools/geraf-local-cuda>)。
- 官方仓库 README 与准备文档中，论文真实数据及权重的发布仍显示待办或占位。严格对齐需要作者的多视角 RF/匹配滤波数据和天线位置、视觉图像及相机标定、参考扫描/网格及坐标变换，以及各场景的实际训练和评分配置。已具备的 MITO 数据适用于真实输入验证。

## 5. GeRaF 1.0

### 已完成工作与结果

1. **合成偏心球。** RF-only 优化与 Poisson 基线，对应本地 RTX 3050、seed 42、8 视角、每视角 64 对共址收发、2,400 个优化步。GeRaF F-score@10 mm 为 0.816，Poisson 约 0.033。双向平均距离约 6.14 对 53.81 mm，GeRaF 包围盒中心误差 3.61 mm。预测 z 向尺寸 130.84 mm，真值直径 84 mm，仍有轴向伪影。合成回波采用同一前向模型，训练尺度、掩膜策略与论文设置存在差异，论文训练预算为 50,000 步。
2. **真实数据入口。** 将 MITO `004_sugar_box / 0_0_0 / exp2 / los` 的 115 个 ADC 转为 GeRaF 数据。全采样包含 56,385 个 chirp，每个四通道、每通道 512 个复数采样。匹配滤波与官方 mmNorm 结果对照的相关系数约 0.9843，峰值位置误差约 8.67 mm。相同坐标上的单复增益校正相对残差约 `5.83e-6`。此项验证覆盖真实输入的坐标、频率和匹配滤波链路。
3. **真实糖盒短训。** 240 步，8,192 和 16,384 chirp，对应抽取后的 64 个复数采样。与全采样 MF 相关性由约 0.683 增至 0.829，网格 F-score@15 mm 从约 0.332 降到 0.0043。8,192 条运行的初始化 F15 为约 0.424，全采样 FFT+Poisson 为约 0.456。真实输入目前为单个 LOS 平面扫描，几何结果对采样、初始化和深度敏感。
4. **深度可辨识性诊断。** 对约 −30 至 +40 mm 做了 15 点深度扫描。RF 损失最小在约 −10 mm，光学评估最优在约 +30 mm（F15 约 0.830，双向均距约 8.95 mm）。零偏移版本 F15 约 0.0043。+30 mm 结果来自事后用参考真值做偏移扫描，汇报时应明确它是诊断结果。
5. **匹配滤波频率修正。** MITO 数据起频约 77.5001 GHz，历史 GeRaF 内核默认约 77.3704 GHz。本地改为可配置，检查三条相关分支在两种频率下的前向与梯度，并保存旧默认回归参照。

### 恢复所需文件

| 用途 | 路径 |
| --- | --- |
| 合成重建的脚本、报告、产物 | [geraf1_offcenter.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/geraf1_offcenter.py>)、[合成结果目录](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_合成偏心球>)、[逐次报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_合成偏心球/geraf1_report.json>)。目录内保存网格与对比图 |
| MITO 数据转换及 MF | [geraf_sugar_box_input.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/geraf_sugar_box_input.py>)、[真实转换目录](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/糖盒LOS实测输入>)、[转换报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/糖盒LOS实测输入/conversion_report.json>)、[全采样 MF](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/糖盒LOS实测输入/matched_filter.npz>)。转换后的射频数据位于该目录的 `rf/process/004_sugar_box_los/` |
| 起频验证 | [validate_mf_frequency.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/validate_mf_frequency.py>)、[频率验证报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/糖盒LOS实测输入/mf_frequency_validation.json>)、[旧频率回归参照](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/糖盒LOS实测输入/mf_frequency_legacy_reference.npz>) |
| 短训及加密对照 | [geraf1_sugar_box.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/geraf1_sugar_box.py>)、[8,192 chirp 结果](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_糖盒LOS短训>)、[16,384 chirp 结果](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_糖盒LOS加密对照>)。各目录内有 `training_report.json`、所选 MF、权重与网格 |
| 深度扫描及评价 | [geraf1_depth_scan.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/geraf1_depth_scan.py>)、[深度扫描结果](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_糖盒LOS深度偏移>)、[全部偏移 JSON](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_糖盒LOS深度偏移/depth_scan_all.json>)、[深度扫描 PDF](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF1_糖盒LOS深度偏移/depth_scan.pdf>)、[通用网格评价](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/evaluate_geraf_meshes.py>) |
| 待核实工作站任务 | [射线密度服务器包](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-ray-density-server.tar.gz>)、[收尾实验包](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-reproduction-closeout.tar.gz>)、[收尾包 SHA-256](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-reproduction-closeout.tar.gz.sha256>)、[geraf1_closeout.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/geraf1_closeout.py>)、[收尾入口源码](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/run_reproduction_closeout.sh>)、[汇总脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/collect_reproduction_closeout.py>) |

射线密度包曾在服务器解包并进入 CUDA 扩展编译，日志截图可见 `results/20261117T060935Z-1808819/`。期间曾有执行目录错误及重复 tmux 会话，之后用户询问如何终止。没有该批完整结果或实际终止的记录。收尾包已做本地小规模预检，设计包含两档射线网格、四个固定深度偏移及三随机种子的对照，远程完整结果待确认。

## 6. GeRaF 2.0

### 已完成工作与结果

| 实验 | 结果及可支持的判断 |
| --- | --- |
| RTX 5090 最小链路 | PyTorch CUDA 环境下编译并验过扩展前向/反传。2 帧合成 RF 上跑通 NeuS、Stage 1 和 Stage 2，导出 `mesh.ply`、`smoke_report.json`，以及安装日志 |
| 合成偏心球和外壳遮挡 | RTX 3050 运行后，在 RTX 5090 复跑。seed 42、8 视角 × 64 对、视觉训练约 250 步、两段 RF 各 200 步、`41³` SDF 导出。工作站偏心球双向均距约 29.06 → 24.38 → 20.18 mm（初始化、Stage 1、Stage 2），外壳外表面约 12.59 → 15.27 → 11.03 mm。当前合成 RF 流程没有导出独立内球 |
| 等步数消融 | 同一 Stage 1 权重再训练 200 步，A 继续 Stage 1，B 完整 Stage 2，C Stage 2 去视觉深度。偏心球双向均距分别约 22.97、17.56、19.25 mm，外壳约 20.16、11.82、15.44 mm。B 对两例的外表面更好，三路未恢复独立内球 |
| 51 项批量 | 进度文件显示 51/51、0 失败、1,369 秒。45 个 RF 配置覆盖 200/600/1,200 步，未发现独立内球。6 个 GT SDF 阳性对照可导出内球，两种网络的内球 F-score@5 mm 中位数均为 1.000，支持本次内球检测与网格提取逻辑可用。其中表现最佳的外表面组合，双向平均距离跨种子中位数约 5.43 mm |
| 内球回波及加权诊断 | 已知壳表面搜索条件下，内球移动对应约 2–3 mm 的匹配滤波峰值变化。默认采样实际落入内球区域的比例约 0.45%。3 个配对 seed 将内球区域采样权重放大 50 倍，有效权重约由 0.44% 到 17.97%，仍无独立内球 |
| 真值几何回代 | 固定真实 SDF、拟合反射，并做延长拟合、采样加密、透射率置一和固定反射率对照。回代比较的是留出视角的回波拟合。1,200 步幅度校准后，内球附近 NRMSE 为仅外壳 0.961、加入真值内球 0.952。透射率置一后两值为 0.898、0.948。可继续检查合成复数回波叠加与当前沿射线累计透射渲染的兼容性 |
| 原文配置对齐 | 已准备论文目标配置并做本地缩小版一小步检查。当前主试验使用 4 层、64 隐藏维、无位置编码，RF 两阶段分别用 200 步验证。论文报告的主设置使用更大的网络，RF 两阶段各 100,000 步。详细差异和原文设置出处见对齐配置。论文的主实验是实际隐藏物体，包含参考对齐、采样和 F-score@15 mm，当前合成外壳主要用外表面和 F-score@5 mm。服务器 10 步基准和论文规模训练尚无已确认产物 |

### 恢复所需文件

| 用途 | 路径 |
| --- | --- |
| 最小验证 | [smoke_test_geraf.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/smoke_test_geraf.py>)、[最小验证 JSON](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/smoke_report.json>)、[网格](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/mesh.ply>)、[安装日志](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-setup.log>)、[网格环境验证](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/雷达网格验证>) |
| 合成标准实验 | [synthetic_rf_experiment.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/synthetic_rf_experiment.py>)、[初次偏心球](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/偏心球实验>)、[初次外壳](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/球壳遮挡实验>)、[RTX 5090 复跑](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_工作站复跑>)、[偏心球报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_工作站复跑/work_dirs/offcenter_sphere/experiment_report.json>)、[外壳报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_工作站复跑/work_dirs/occluding_shell/experiment_report.json>) |
| 等步数控制 | [rf_depth_ablation.py](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/rf_depth_ablation.py>)、[结果目录](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_等步数对照>)、[偏心球报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_等步数对照/work_dirs/offcenter_ablation/ablation_report.json>)、[外壳报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/RTX5090_等步数对照/work_dirs/shell_ablation/ablation_report.json>) |
| 批量和筛选 | [批量代码](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/inner_batch_experiments.py>)、[服务器入口](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/run_inner_batch_server.sh>)、[筛选代码](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/screen_inner_batch.py>)、[批量服务器包](<E:/DeskTop/毫米波三维重建复现/geraf-inner-batch-01.tar.gz>)、[筛选结果](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF_批量实验01/筛选结果.md>)、[全部结果](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF_批量实验01/results>)、[进度](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF_批量实验01/results/progress.json>)。该目录保留逐 seed、配置和步数的报告，并有 `manifest.json`、`screening.json`。[外壳几何示例](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF_批量实验01/results/seed_44/uniform_w1_d4/step_1200/mesh.ply>)、[GT SDF 网格示例](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/GeRaF_批量实验01/results/seed_44/geometry_original/step_1200/mesh.ply>) |
| 回波、权重与真值回代 | [回波诊断脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/rf_inner_echo_diagnostic.py>)、[SDF 检查脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/inspect_inner_sdf.py>)、[回波产物](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/内球回波诊断>)、[权重脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/rf_inner_weight_experiment.py>)、[权重对照报告](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/内球区域加权对照/inner_weight_report.json>)、[真值回代脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/rf_oracle_geometry.py>)、[回代报告与各项对照](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/真值几何回代>) |
| 论文设置对齐 | [对齐配置目录](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/原文对齐配置>)，其中 `settings_alignment.json` 保存设置来源和差异，另外有 GeRaF 1、GeRaF 2 两阶段及 NeuS 的配置。[对齐准备脚本](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/prepare_paper_alignment.py>)、[服务器预检入口源码](<E:/DeskTop/毫米波三维重建复现/GeRaF-SENS/tools/prepare_alignment_server.sh>)、[部署包](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-paper-alignment.tar.gz>)、[SHA-256](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-paper-alignment.tar.gz.sha256>)、[本地入口预检日志](<E:/DeskTop/毫米波三维重建复现/_tools/paper-alignment-entry-test.log>) |
| 早期工作站部署及拉回的原始结果 | [环境与代码包](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090.tar.gz>)、[RF 实验包](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090-rf-experiments.tar.gz>)、[合成 RF 结果 TAR](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-rf-results.tar.gz>)、[消融结果 TAR](<E:/DeskTop/毫米波三维重建复现/GeRaF-5090_结果/geraf-depth-ablation-results.tar.gz>) |

### 接续边界

GeRaF 两版共用部分采集和物理建模框架。GeRaF 1.0 以 RF 反推 SDF，光学数据可作评估参考。GeRaF 2.0 另外将视觉 SDF 用在训练中。当前合成数据、实测替代数据、训练预算和论文协议应作为不同实验设置阅读。合成内球未恢复的结论适用于当前场景、前向模型、实现及已试配置，真实场景中的性能需要使用相应公开或作者提供的数据重新验证。

## 7. WiP

WiP 延续 mmNorm 的雷达法向路径，尝试让同一体素保有多个法向峰，以应对多个小面同处一个毫米波分辨单元。论文公开了方法描述及模拟示例。Fig. 3 与 Fig. 6 使用几何建模的物体，通过自由空间路径损耗模型估计反射信号。原文第 3.2 节写明后续反演仍在推进。

可按 [WiP 原文第 2–3 页](<E:/DeskTop/zotero-pdf2zh/server/translated/Dodds 等 - 2026 - WiP Super-Resolution mmWave Normal Estimation.pdf>) 复查以下设计。式 (2) 以方向相关的 sinc 权重对每个候选法向做相干回投，在每体素保留最多 K 个峰，形成多法向体素场。文中提出对多法向峰用 HDBSCAN 聚类，再接 mmNorm 式反演及等值面优化。代码对照入口为 [mmNorm 源目录](<E:/DeskTop/毫米波三维重建复现/mmNorm/src>) 和 [mmNorm 三方法对照产物](<E:/DeskTop/毫米波三维重建复现/results/baselines>)。WiP 没有单独的本地仓库、数据目录或重建结果可交接。公开检索入口见 [作者主页](https://laura-dodds.github.io/) 和 [MobiCom WiP 日程](https://www.sigmobile.org/mobicom/2026/accepted_wip_schedule.html)。

若后续决定继续做 WiP，最小可验收实验是使用已知凹陷几何与同一合成雷达观测，控制孔径、带宽和噪声，分别测单峰与多峰的法向角误差、峰召回和凹陷深度误差。需要记录式 (2) 实现、法向角网格、峰值筛选和聚类设置。此项目前处于待做状态。

## 8. 服务器定位与接续

历史服务器为 `inspur-NF5280A6`，登录入口 `ssh liuchang@111.115.5.104`。用户数据以 `~/PersonalData` 访问，同一数据盘在历史记录里也显示为 `/data/PersonalData/LiuChang`。服务器有两张 RTX 5090，已有任务通常使用 `/opt/miniforge3/envs/torch-common/bin/python`。本次整理尝试非交互只读登录，服务器要求有效密钥或密码，因此下列是历史记录中的路径和状态。登录凭据通过用户自己的终端输入。

| 服务器路径，基于 `~/PersonalData/` | 有证据支持的内容 |
| --- | --- |
| `mmnorm-spoon/` | 已完成五组重建和频率干涉基线。`incoming/` 为上传区，`logs/` 为日志，`.venv/` 为运行环境，`build/ray_tracing/ray_tracing.so` 为扩展。`results/{los,nlos}/`、`results/sugar_box/`、`results/mug/nlos/`、`results/baselines/` 保存主要结果 |
| `GeRaF-5090/` | Blackwell 工作树和 `.venv-blackwell/`。`work_dirs/synthetic_smoke/` 有最小验证报告及网格，`geraf-setup.log` 是安装日志 |
| `GeRaF-5090-rf-experiments/` | 初期真实工作站上的合成 RF 实验和等步数实验目录。两类产物已有对应的本地回传包 |
| `geraf-inner-batch-01/` | `results/progress.json` 截图核实 51/51 完成并有本地回传结果 |
| `geraf-ray-density/` | 曾从该目录运行 `bash run_on_server.sh 1`，看到 CUDA 编译日志，最终状态待登录核对 |
| `geraf-paper-alignment/`、`geraf-reproduction-closeout/` | 本地部署包中的预期解包目录。先在服务器确认存在和实际运行状态，再决定是否使用包内 `prepare_alignment.sh`、`run_closeout.sh` |

有账号的接手人可以先执行下面的只读检查。`tmux ls` 用于恢复已有会话，出现嵌套提示时可在已有 tmux 内用 `tmux switch-client -t 会话名`。实际运行应根据现场 GPU 状态选卡。单卡通过 UUID 暴露后，程序中的 `GPU 0` 是进程内的编号。

```bash
ssh liuchang@111.115.5.104
tmux ls
nvidia-smi
cd ~/PersonalData
for d in mmnorm-spoon GeRaF-5090 GeRaF-5090-rf-experiments geraf-inner-batch-01 geraf-ray-density geraf-paper-alignment geraf-reproduction-closeout; do
  if [ -d "$d" ]; then
    printf '\n%s\n' "$d"
    find "$d" -maxdepth 3 -type f \( -name 'progress.json' -o -name 'summary.json' -o -name 'run.log' \) -print
  fi
done
```

如果主要目标是继续产出能汇报的原文对比，可先把 mmNorm 的选定样本和方法协议核对完成。GeRaF 1.0 优先复核真实输入上 RF 损失与几何深度的偏差，GeRaF 2.0 优先复核可获得的原文输入与当前回波模型差异。WiP 目前可从论文里的可控几何试验开始做方法验证。

