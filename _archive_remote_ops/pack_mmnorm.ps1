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
