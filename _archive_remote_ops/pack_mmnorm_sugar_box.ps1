$ErrorActionPreference = 'Stop'

$repo = Join-Path $PSScriptRoot 'mmNorm'
$send = Join-Path $PSScriptRoot 'mmNorm_sugar_box_upload'
$sample = 'sample_data/004_sugar_box/robot_collected/0_0_0/exp2'
New-Item -ItemType Directory -Path $send -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'mmnorm_sugar_box.sh') -Destination $send -Force

foreach ($mode in 'los', 'nlos') {
    $relativeRaw = "$sample/$mode/unprocessed/radars/77_ghz"
    $raw = Join-Path $repo $relativeRaw
    $adc = @(Get-ChildItem -LiteralPath (Join-Path $raw 'radar_data') -File -Filter '*.bin')
    $poses = @(Get-ChildItem -LiteralPath $raw -File -Filter 'antenna*.npz')
    $robot = @(Get-ChildItem -LiteralPath $raw -File -Filter 'continuous*.pkl')
    if ($adc.Count -ne 115 -or $poses.Count -ne 1 -or $robot.Count -ne 1) {
        throw "Unexpected input count for $mode"
    }
    $files = @("$sample/experiment_info.json")
    $files += @($adc | Sort-Object Name | ForEach-Object { "$relativeRaw/radar_data/$($_.Name)" })
    $files += @(($poses + $robot) | ForEach-Object { "$relativeRaw/$($_.Name)" })
    $tempList = New-TemporaryFile
    $archive = "sugar-box-$mode.tar"
    $path = Join-Path $send $archive
    $part = "$path.part"
    try {
        $files | Set-Content -LiteralPath $tempList.FullName -Encoding ascii
        tar.exe -C $repo -cf $part -T $tempList.FullName
        if ($LASTEXITCODE -ne 0) { throw "tar failed for $mode" }
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash.ToLowerInvariant()
        Move-Item -LiteralPath $part -Destination $path -Force
        "$hash  $archive" | Set-Content -LiteralPath "$path.sha256" -Encoding ascii
        Get-Item -LiteralPath $path | Select-Object Name, Length
    }
    finally {
        Remove-Item -LiteralPath $tempList.FullName
    }
}
