# mmNorm 今晚复现流程

**任务**：用作者公开的 031_spoon、Exp 2 数据，在工作站从原始 77 GHz 雷达 ADC 和机械臂位姿重跑 **NLOS（纸板遮挡）** 与 **LOS（无遮挡）**。每组完成法向估计、RSDF 构建、等值面优化，并导出点云。优先跑 NLOS，LOS 作为同一物体的无遮挡对照。今晚的结果对应单物体、单次实验的代码复现。GeRaF 1.0/2.0 留到其各自的场景数据和环境准备好后再跑。

固定源码版本：`db0db5ece51e10ea8e670e3f1629c8df66f71919`。工作站说明列出 Ubuntu 24.04、两张 RTX 5090 和 CUDA 12.8。脚本用个人 venv 继承工作站的 PyTorch，在 RTX 5090 上重新编译 CUDA 模块。原版 `setup.py` 默认安装 CUDA 11.5 的 PyTorch，并指定 `sm_86`，其中第二条编译命令还把 SAR 成像源码当作法向核源码。脚本分别使用正确的源文件，以 `sm_120` 编译。 [作者代码](https://github.com/signalkinetics/mmNorm/tree/db0db5ece51e10ea8e670e3f1629c8df66f71919) · [NVIDIA 算力表](https://developer.nvidia.com/cuda/gpus)

## 1. 登录工作站并建立实验目录

按《新工作站使用说明》登录 SSH。以下 Linux 命令在服务器执行。`~/PersonalData` 是说明中给出的 SSD 个人目录入口。若入口尚未配置，可把后续服务器上的 `~/PersonalData/mmnorm-spoon` 和 SFTP 目录统一改到你有写权限且空间够的目录。

```bash
test -d "$HOME/PersonalData" && mkdir -p ~/PersonalData/mmnorm-spoon/incoming
cd ~/PersonalData/mmnorm-spoon
df -h .
free -h
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi
```

- 磁盘给本次实验预留 **至少 30 GB**，包含上传包、解包输入、两组中间结果和环境缓存。两组串行时，运行前建议有 **至少 32 GiB 可用内存**。实际峰值以工作站观测为准。
- 从 `nvidia-smi` 选一张空闲卡并记下它的 **GPU UUID**。接下来统一通过 `CUDA_VISIBLE_DEVICES` 指定同一张卡。
- 包的实际大小约为 NLOS **3.81 GB**、LOS **3.77 GB**。10 MB/s 的持续上传速度下，上传两组约需 **13 分钟**。以你实际看到的速度为准。

## 2. Windows 打包数据和源码

在本机 PowerShell 中复制这一整段。只包含重建实际读取的 ADC `.bin`、机械臂记录 `.pkl`、位姿 `.npz`、场景配置和每组很小的官方最终点云。

```powershell
$desk = 'E:\DeskTop\毫米波三维重建复现'
$repo = Join-Path $desk 'mmNorm'
$send = Join-Path $desk 'mmNorm_上传包'
New-Item -ItemType Directory -Path $send -Force | Out-Null
$revision = 'db0db5ece51e10ea8e670e3f1629c8df66f71919'
$sample = 'sample_data/031_spoon/robot_collected/180_180_180/exp2'
$result = 'opt_output_optimization_result.npz'

function Write-MmNormChecksum([string]$file) {
    $path = Join-Path $send $file
    $sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
    "$sha  $file" | Set-Content -LiteralPath "$path.sha256" -Encoding ascii
}

git -C $repo archive --format=tar "--output=$send\mmnorm-code.tar" $revision
if ($LASTEXITCODE -ne 0) { throw '代码打包失败' }
Write-MmNormChecksum 'mmnorm-code.tar'
Copy-Item -LiteralPath (Join-Path $desk 'mmnorm_spoon.sh') -Destination $send -Force

foreach ($mode in 'nlos', 'los') {
    $rawPrefix = "$sample/$mode/unprocessed/radars/77_ghz"
    $raw = Join-Path $repo $rawPrefix
    $adc = @(Get-ChildItem -LiteralPath (Join-Path $raw 'radar_data') -File -Filter '*.bin')
    $poses = @(Get-ChildItem -LiteralPath $raw -File -Filter 'antenna*.npz')
    $robot = @(Get-ChildItem -LiteralPath $raw -File -Filter 'continuous*.pkl')
    $expected = if ($mode -eq 'nlos') { 116 } else { 115 }
    if ($adc.Count -ne $expected -or $poses.Count -ne 1 -or $robot.Count -ne 1) {
        throw "$mode 输入文件数不匹配"
    }
    $files = @("$sample/experiment_info.json", "$sample/$mode/processed/radars/77_ghz/optimization/$result")
    $files += @($adc | ForEach-Object { "$rawPrefix/radar_data/$($_.Name)" })
    $files += @(($poses + $robot) | ForEach-Object { "$rawPrefix/$($_.Name)" })
    $list = Join-Path $send "spoon-$mode-files.txt"
    $files | Set-Content -LiteralPath $list -Encoding ascii
    $archive = "spoon-$mode.tar"
    tar.exe -C $repo -cf (Join-Path $send $archive) -T $list
    if ($LASTEXITCODE -ne 0) { throw "$mode 数据打包失败" }
    Write-MmNormChecksum $archive
    Get-Item -LiteralPath (Join-Path $send $archive) | Select-Object Name, Length
}
Set-Location -LiteralPath $send
```

## 3. SFTP 上传，同时准备环境

从 PowerShell 当前的上传包目录进入 SFTP。SSH 主机、端口和用户名填工作站发给你的信息，认证时按客户端提示输入。默认端口是 22，使用其他端口时保留 `-P`。

```powershell
$sshServer = Read-Host '工作站主机或 IP'
$sshUser = Read-Host '工作站用户名'
$sshPort = Read-Host 'SSH 端口'
if ([string]::IsNullOrWhiteSpace($sshPort)) { $sshPort = '22' }
sftp.exe -P $sshPort "$sshUser@$sshServer"
```

在 `sftp>` 提示符中输入下面的命令。先上传前三个小文件，完成后可立即在另一个 SSH 窗口执行第 4 步，同时继续上传大数据。

```text
cd PersonalData/mmnorm-spoon
put mmnorm_spoon.sh
cd incoming
put mmnorm-code.tar
put mmnorm-code.tar.sha256
put spoon-nlos.tar
put spoon-nlos.tar.sha256
put spoon-los.tar
put spoon-los.tar.sha256
```

上传大文件若断线，重连并进入相同的 `incoming` 目录，对传到一半的文件执行 `reput spoon-nlos.tar` 或 `reput spoon-los.tar`。校验和不匹配时，将对应的完整文件重新 `put` 一次。

## 4. 在 tmux 里编译和自检

以下命令在服务器执行。先创建会话，再在会话内部进入工作目录并设置 GPU。

```bash
tmux new -s mmnorm
```

```bash
cd ~/PersonalData/mmnorm-spoon
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
read -r -p '粘贴空闲 RTX 5090 的 GPU UUID：' CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES
bash mmnorm_spoon.sh prepare
```

确认最后出现 `Environment ready`。自检会实际执行一次 PyTorch GPU 运算，编译并导入 `ray_tracing`，加载两个预编译 CUDA 核并检查入口符号。详细日志在 `logs/prepare-*.log`。

若 PyPI 下载超时，可临时用镜像执行 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=60 bash mmnorm_spoon.sh prepare`。 [清华 PyPI 镜像说明](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

若自检报告共享 PyTorch 或 torchvision 版本不配套、无法在 5090 上运行，在**同一 tmux 会话、个人实验目录**中执行下面的命令，再重新准备。该步骤需要访问 PyTorch 的软件包源，下载量可能达到数 GB。 [PyTorch 官方安装表](https://pytorch.org/get-started/previous-versions/)

```bash
./.venv/bin/python -m pip install --upgrade \
    torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
bash mmnorm_spoon.sh prepare
```

若 `nvcc --version` 或 `sm_120` 检查失败，确认服务器的 CUDA 12.8 安装路径。若存在 `/usr/local/cuda-12.8/bin/nvcc`，先执行 `export MMNORM_CUDA_HOME=/usr/local/cuda-12.8`，再重跑 `bash mmnorm_spoon.sh prepare`。编译错误保留在准备日志中。

## 5. 从回波依次重跑 NLOS 和 LOS

**两组都已上传**时，在 tmux 中把两组都排好。命令会检验上传文件、解包，并确保上一条成功才进入下一条。

```bash
cd ~/PersonalData/mmnorm-spoon
bash mmnorm_spoon.sh unpack nlos &&
bash mmnorm_spoon.sh run nlos &&
bash mmnorm_spoon.sh unpack los &&
bash mmnorm_spoon.sh run los
```

**NLOS 已传完、LOS 还在传**时，先执行前两条命令，NLOS 结束后再执行后两条。日志分阶段保存耗时和退出信息：

| 阶段 | 输入 | 生成的文件 |
| --- | --- | --- |
| `01-normals` | ADC、机械臂记录、位姿和实验配置 | `normals/normal_data.npz`，含 SAR 图和法向场 |
| `02-rsdf` | 第一阶段的法向场及雷达数据 | `sdf/sdf.npz`，含 RSDF 和后续优化输入 |
| `03-optimization` | RSDF 和对应的雷达回波 | `optimization/opt_output_optimization_result.npz`，含三维点坐标和等值面偏移 `taus`；另有 `opt_output_full_data.npz` |

- 暂时离开时按 `Ctrl+b`、松开再按 `d`。重新登录后执行 `tmux attach -t mmnorm`。单独的 SSH 窗口可用 `nvidia-smi` 及 `free -h` 查看显存和内存，用 `ls -lt ~/PersonalData/mmnorm-spoon/logs/{nlos,los} 2>/dev/null` 查找最新日志，再用 `tail -f 文件名` 看进度。
- 如上一阶段成功完成并已生成文件，可用 `bash mmnorm_spoon.sh run nlos sdf` 从 RSDF 接着跑，或 `bash mmnorm_spoon.sh run nlos opt` 仅重跑优化。LOS 对应把 `nlos` 改为 `los`。刚中断的阶段从该阶段起重新执行。

## 6. 兜底方案和错误排查

**如果原始回波处理卡住或上传太慢，今晚可以先独立复现 NLOS 等值面优化。** 从本机样例上传 NLOS 的 `sdf.npz`（约 **1.39 GB**）、参考点云和校验和。等值面优化会重新计算并生成点云，输出目录标明使用官方 RSDF。

在已经打开的本机 PowerShell 上传窗口中执行：

```powershell
$scenario = 'nlos'
$source = Join-Path $repo "$sample/$scenario/processed/radars/77_ghz/sdf/sdf.npz"
$destination = "spoon-$scenario-official-sdf.npz"
Copy-Item -LiteralPath $source -Destination (Join-Path $send $destination) -Force
Write-MmNormChecksum $destination
$refDestination = "spoon-$scenario-official-points.npz"
$refSource = Join-Path $repo "$sample/$scenario/processed/radars/77_ghz/optimization/$result"
Copy-Item -LiteralPath $refSource -Destination (Join-Path $send $refDestination) -Force
Write-MmNormChecksum $refDestination
```

在 SFTP 的 `incoming` 下上传这四个文件。在服务器上确认已完成 `prepare`，并且同场景没有进程正在运行，再从指定空闲 GPU 的 tmux 会话执行以下命令。

```text
put spoon-nlos-official-sdf.npz
put spoon-nlos-official-sdf.npz.sha256
put spoon-nlos-official-points.npz
put spoon-nlos-official-points.npz.sha256
```

```bash
bash mmnorm_spoon.sh fallback nlos
```

| 报错或现象 | 怎么处理 |
| --- | --- |
| `no kernel image is available`、`CUDA_ERROR_NO_BINARY_FOR_GPU` | 核对选中的 GPU、Torch CUDA 版本及 `nvcc --list-gpu-code` 是否包含 `sm_120`，然后重跑 `prepare` |
| `libGL.so.1`、`libgomp.so.1` 等动态库找不到 | 记录缺失库的具体名称。先确认共享环境和系统是否已提供对应动态库，再由管理员补系统依赖，或在个人环境补齐 |
| 退出码 137、日志最后只有 `Killed` | 先看 `free -h` 和当前其他任务的内存使用。保留阶段日志，等待资源释放或改跑上述仅优化方案 |
| 找不到 `experiment_info.json`、雷达 `.bin` 或位姿 | 回到 `unpack` 重新查校验，确认这个现象发生在哪个场景；正常情况下脚本会检查 NLOS 116 个、LOS 115 个 ADC 文件 |
| RSDF 后无法生成点云或结果偏差明显 | 看 `03-optimization` 的报错，核对源数据和场景是否对应。用官方 RSDF 对同场景跑一遍，定位出问题的阶段 |

## 7. 验收与下载结果

每组生成的最终点云必须是非空、有限数值的 `N × 3`，并有有限的 `taus`。脚本从原始坐标直接与作者发布的同场景点云比较，输出双向平均最近邻距离和 15 mm 阈值下的 F-score。对照用的官方样例在本机核对过，**LOS 4,972 点，NLOS 4,899 点**。优化会随机选择部分天线，点数和偏移量不要求与发布样例逐位相同。这个 F-score 比较的是**重跑点云与作者点云**，论文里以独立真值计算的准确率需要另行评估。

```text
results/nlos/reproduced.ply            重跑的 NLOS 点云
results/nlos/official.ply              作者发布的 NLOS 点云
results/nlos/comparison.json           NLOS 对照数值
results/los/                           LOS 的同类文件
results/nlos-from-official-sdf/         使用官方 RSDF 时的独立结果
logs/{nlos,los}/                       分阶段日志及耗时
logs/source-commit.txt                  源码版本
logs/python-packages.txt               环境版本
```

建议在第一次验收时把 `results` 和 `logs` 下载到本机。PowerShell 进入希望保存结果的位置，重开 SFTP 并进入 `PersonalData/mmnorm-spoon`，然后执行：

```text
get -r results
get -r logs
```

用 CloudCompare 导入同一场景的两个 PLY 点云，设成两种颜色，分别查看俯视和侧视。记录两组耗时、点数、双向距离和是否存在明显错位。今晚两组均从 ADC 生成三个阶段输出且点云能打开，即完成单物体端到端复现的运行目标。若只有 NLOS 或只用官方 RSDF 进入优化，按已完成的场景和起始阶段记录结果。
