param(
    [string]$ThesisZip,
    [string]$EnglishZip,
    [switch]$GreekOnly,
    [switch]$CheckOnly,
    [ValidateSet(2,4,8)][int]$BatchSize = 8
)
$ErrorActionPreference = 'Stop'
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if (-not $ThesisZip) { $ThesisZip = Join-Path $PSScriptRoot 'locked' }
if (-not $EnglishZip) { $EnglishZip = Join-Path $desktop 'XLMR_Inputs.zip' }
$training = Join-Path $env:LOCALAPPDATA 'XLMR_Training'
$python = Join-Path $training '.venv-cuda\Scripts\python.exe'
$model = Join-Path $training 'xlmr-base-local'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Existing training Python was not found: $python" }
if (-not (Test-Path -LiteralPath $ThesisZip)) { throw "Extract the full comparison ZIP alongside this script, or pass -ThesisZip. Missing: $ThesisZip" }
$env:PYTHONUTF8 = '1'
$mode = if ($GreekOnly) { 'greek-only' } else { 'bilingual' }
$out = Join-Path $training "matched-$mode-batch$BatchSize"
$arguments = @('-u', (Join-Path $PSScriptRoot 'compare.py'), '--thesis', $ThesisZip, '--model', $model, '--output', $out, '--batch-size', "$BatchSize")
if ($CheckOnly) {
    $arguments += '--check-only'
} elseif (-not $GreekOnly) {
    if (-not (Test-Path -LiteralPath $EnglishZip -PathType Leaf)) { throw "Missing English inputs: $EnglishZip" }
    $arguments += @('--english-zip', $EnglishZip)
}
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Comparison exited with code $LASTEXITCODE." }
if (-not $CheckOnly) { Write-Host "Aggregate results: $out\comparison_summary.json" }
