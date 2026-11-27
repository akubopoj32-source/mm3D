# 毫米波三维重建复现与实验工作区

本工作区用于近场毫米波雷达穿遮挡三维重建论文复现（`mmNorm`、`GeRaF 1.0`、`GeRaF 2.0`、`WiP`）及后续自采平台实验。

## 目录结构

| 目录 / 文件 | 用途说明 |
| :--- | :--- |
| `mmNorm/` | MIT `mmNorm`（MobiSys '25）官方代码仓（Git 分支 `main`）及已解压的 MITO 样本数据（`sample_data/`） |
| `GeRaF-SENS/` | EPFL `GeRaF 1.0 / 2.0`（NeurIPS '25 / CVPR '26）代码仓（Git 分支 `work/antigravity-geraf-debug`，含深度漂移与薄壳解耦修复） |
| `mmNorm_真值评估/` | `mmNorm` 真值配准、SAR 阈值与频率干涉基线脚本及评估输出 |
| `results/` | `mmNorm` 复现重建结果与三方法对比图 |
| `GeRaF-5090_结果/` | `GeRaF 1.0 / 2.0` 在 RTX 5090 工作站上的复现日志、诊断图与薄壳解耦验证产物 |
| `汇报材料/` | 组会汇报 PPT、同步 PDF 预览、汇总对比图、国内外研究现状图及论文高清公式截图 |
| `阶段性发现与记录/` | 按时间归档的复现排查记录、技术路线梳理与硬件选题调研报告 |
| `_tools/` | 本地 Python 虚拟环境（`mmnorm-eval-venv`）与辅助下载工具（**请勿移动路径**） |
| `_archive_remote_ops/` | 历史远程服务器打包脚本与传输记录归档 |
| `四篇毫米波论文复现交接_Antigravity.md` | 阶段交接总文档 |

## 本地 Python 环境

- **评估与绘图虚拟环境**：`_tools\mmnorm-eval-venv\Scripts\python.exe`（含 PyMuPDF / Open3D / Matplotlib 等）
- **系统 Python 3.12**：`python`（含 `python-pptx` / `Pillow`）

## 后续自采实验建议目录

开展 `TI AWR1843 + DCA1000 + XY 平台` 实测实验时，建议在根目录新建独立目录 `my_radar_exp/`，与上游复现仓库 `mmNorm/`、`GeRaF-SENS/` 保持隔离。
