param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
$env:VXM_BACKEND = "pytorch"
$env:NEURITE_BACKEND = "pytorch"

if (-not $env:VXM_BATCH_SIZE) { $env:VXM_BATCH_SIZE = "32" }
if (-not $env:VXM_NUM_WORKERS) { $env:VXM_NUM_WORKERS = "0" }
if (-not $env:VXM_LOAD_TO_MEMORY) { $env:VXM_LOAD_TO_MEMORY = "1" }
if (-not $env:VXM_PIN_MEMORY) { $env:VXM_PIN_MEMORY = "1" }
if (-not $env:VXM_PERSISTENT_WORKERS) { $env:VXM_PERSISTENT_WORKERS = "0" }
if (-not $env:VXM_PREFETCH_FACTOR) { $env:VXM_PREFETCH_FACTOR = "2" }
if (-not $env:VXM_USE_AMP) { $env:VXM_USE_AMP = "1" }
if (-not $env:VXM_RESUME_TRAINING) { $env:VXM_RESUME_TRAINING = "1" }
if (-not $env:VXM_CUDNN_BENCHMARK) { $env:VXM_CUDNN_BENCHMARK = "0" }
if (-not $env:VXM_DISABLE_TQDM) { $env:VXM_DISABLE_TQDM = "0" }
if (-not $env:VXM_PHASE_CACHE_MODE) { $env:VXM_PHASE_CACHE_MODE = "shift" }

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "Project:" $ProjectRoot
Write-Host "Python :" $PythonExe
Write-Host "Start training..."

& $PythonExe -X utf8 "$ProjectRoot\src\train.py"
exit $LASTEXITCODE
