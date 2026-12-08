# Usage : .\svg.ps1 C:\chemin\image.png   -> crée image.svg à côté de l'image
param([Parameter(Mandatory)][string]$Image)
$Image = (Resolve-Path $Image).Path
$root = $PSScriptRoot
$work = Join-Path $env:TEMP ("unlimited-svg-" + [guid]::NewGuid())
New-Item -ItemType Directory $work | Out-Null
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONIOENCODING = "utf-8"
Push-Location $work
try {
    & "$root\.venv-svg-win\Scripts\python.exe" -X utf8 "$root\infer_win.py" $Image
    if ($LASTEXITCODE -ne 0) { throw "Échec (voir $work\output.txt)" }
    $out = [IO.Path]::ChangeExtension($Image, ".svg")
    Copy-Item output.svg $out -Force
    Write-Host "SVG : $out"
} finally { Pop-Location }
