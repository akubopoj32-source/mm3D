$ErrorActionPreference = 'Stop'

$repo = Join-Path $PSScriptRoot 'mmNorm'
$send = Join-Path $PSScriptRoot 'mmNorm_mug_upload'
$sample = '025_mug/robot_collected/90_180_230/exp2'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'mmNorm_真值评估/025_mug_source_manifest.json') -Raw | ConvertFrom-Json
$inputs = @($manifest.members | Where-Object { $_.kind -eq 'experiment_info' -or $_.kind -like 'nlos_*' })
if ($inputs.Count -ne 119 -or @($inputs | Where-Object { $_.kind -eq 'nlos_adc' }).Count -ne 116) {
    throw 'Unexpected mug archive contents'
}
$files = foreach ($inputFile in $inputs) {
    if (!$inputFile.file.StartsWith("$sample/") -or $inputFile.file -match '(^|/)\.\.(/|$)|[:\\]') {
        throw "Unexpected path in download manifest: $($inputFile.file)"
    }
    $relative = "sample_data/$($inputFile.file)"
    $local = Get-Item -LiteralPath (Join-Path $repo $relative)
    if ($local.Length -ne $inputFile.size) {
        throw "Unexpected size: $($inputFile.file)"
    }
    $relative
}
New-Item -ItemType Directory -Path $send -Force | Out-Null
$archive = 'mug-nlos.tar'
$path = Join-Path $send $archive
$part = "$path.part"
$tempList = New-TemporaryFile
try {
    $files | Set-Content -LiteralPath $tempList.FullName -Encoding ascii
    tar.exe -C $repo -cf $part -T $tempList.FullName
    if ($LASTEXITCODE -ne 0) { throw 'tar failed' }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash.ToLowerInvariant()
    Move-Item -LiteralPath $part -Destination $path -Force
    "$hash  $archive" | Set-Content -LiteralPath "$path.sha256" -Encoding ascii
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'mmnorm_mug.sh') -Destination $send -Force
    Get-Item -LiteralPath $path | Select-Object Name, Length
}
finally {
    Remove-Item -LiteralPath $tempList.FullName
}

