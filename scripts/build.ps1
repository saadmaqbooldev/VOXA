<#
.SYNOPSIS
    Builds the distributable VOXA folder. Roadmap Chunk 9.1.

.DESCRIPTION
    Wraps PyInstaller so the build is one command and the same every time, and
    records what it produced. Run from the repository root:

        powershell -ExecutionPolicy Bypass -File scripts\build.ps1

    The result is dist\VOXA\, which is the folder you distribute. It runs on a
    Windows machine with no Python installed.

.PARAMETER SkipChecks
    Skip the pre-build verification. The checks exist because a build is only as
    trustworthy as the code going into it: shipping a bundle whose golden-vector
    self-test fails means shipping a tool that refuses to start.

.PARAMETER Clean
    Remove build\ and dist\ first. Slower, but the honest way to reproduce a
    build, since PyInstaller caches aggressively in build\.
#>
[CmdletBinding()]
param(
    [switch]$SkipChecks,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "No virtualenv at .venv. Run 'make setup' (or py -3.11 -m venv .venv) first."
}

function Write-Step($message) {
    Write-Host ""
    Write-Host "==> $message" -ForegroundColor Cyan
}

# --- preconditions -----------------------------------------------------------

Write-Step "Checking model artifacts"
$ModelsDir = Join-Path $ProjectRoot "models"
$Required = @(
    "bundle_v1.json", "xgboost_v1.json", "tabnet_v1.zip",
    "preprocessor_inference_v1.joblib", "calibrators_v1.joblib", "ensemble_v1.json"
)
$missing = $Required | Where-Object { -not (Test-Path (Join-Path $ModelsDir $_)) }
if ($missing) {
    # Model artifacts are gitignored (ADR-0003), so a fresh clone has none. The
    # build must fail loudly here rather than produce a bundle that cannot start.
    throw "Missing model artifacts in models\: $($missing -join ', '). Export them with 'python -m training.models.export_inference_bundle'."
}
$modelSize = [math]::Round(((Get-ChildItem $ModelsDir -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "    $($Required.Count) required artifacts present, models\ is $modelSize MB"

if (-not $SkipChecks) {
    Write-Step "Verifying the bundle before freezing it"
    & $Python -c "from voxa.core.inference.engine import get_engine; r = get_engine().self_test(); print(f'    golden self-test OK: {r.verdict} {r.ensemble_probability:.4f}')"
    if ($LASTEXITCODE -ne 0) { throw "Golden-vector self-test failed. Do not ship this bundle." }

    Write-Step "Regression suite"
    & $Python -m pytest tests/regression -q --no-cov
    if ($LASTEXITCODE -ne 0) { throw "Regression suite failed. The model's behaviour changed; do not ship." }
}

# --- build -------------------------------------------------------------------

if ($Clean) {
    Write-Step "Cleaning build\ and dist\"
    foreach ($dir in @("build", "dist")) {
        if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
    }
}

Write-Step "Running PyInstaller (this takes several minutes)"
$started = Get-Date
& $Python -m PyInstaller --noconfirm voxa.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }
$elapsed = (Get-Date) - $started

# --- report ------------------------------------------------------------------

$DistDir = Join-Path $ProjectRoot "dist\VOXA"
$Exe = Join-Path $DistDir "voxa.exe"
if (-not (Test-Path $Exe)) { throw "Build reported success but $Exe is missing." }

$bytes = (Get-ChildItem $DistDir -Recurse -File | Measure-Object Length -Sum).Sum
$sizeMb = [math]::Round($bytes / 1MB, 1)
$fileCount = (Get-ChildItem $DistDir -Recurse -File | Measure-Object).Count

Write-Step "Measuring cold start"
# Task 6: measure and record. `version` is the cheapest command that still
# proves the frozen interpreter and the packaged code both load.
$coldStart = Measure-Command { & $Exe version | Out-Null }

Write-Host ""
Write-Host "Build complete" -ForegroundColor Green
Write-Host "    output      : $DistDir"
Write-Host "    size        : $sizeMb MB across $fileCount files"
Write-Host "    build time  : $([math]::Round($elapsed.TotalMinutes, 1)) min"
Write-Host "    cold start  : $([math]::Round($coldStart.TotalSeconds, 2)) s (voxa.exe version)"
Write-Host ""
Write-Host "Next: copy dist\VOXA to a clean machine and run 'voxa.exe gui'." -ForegroundColor Yellow
Write-Host "Expect a SmartScreen warning: the executable is unsigned. See docs\installation.md." -ForegroundColor Yellow
