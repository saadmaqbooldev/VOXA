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

# The required file list is DERIVED from the manifest the application will actually
# load, not hardcoded. It used to name the bundle_v1 artifacts explicitly, which was
# worse than wrong -- it kept passing. After bundle_v3 was exported, this step
# confirmed that v1's files were present while the frozen app loaded v3, so a build
# with v3's artifacts missing would have succeeded and shipped an app that cannot
# start. The manifest names its own artifacts; ask it.
$ManifestName = & $Python -c "from voxa.config import settings; print(settings.bundle_manifest)"
if ($LASTEXITCODE -ne 0) { throw "Could not read settings.bundle_manifest." }
$ManifestPath = Join-Path $ModelsDir $ManifestName
if (-not (Test-Path $ManifestPath)) {
    # Model artifacts are gitignored (ADR-0003), so a fresh clone has none. The
    # build must fail loudly here rather than produce a bundle that cannot start.
    throw "No bundle manifest at $ManifestPath. Export one with 'python -m training.research.export_bundle'."
}

$Manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json
$Required = @($ManifestName)
foreach ($property in $Manifest.artifacts.PSObject.Properties) { $Required += $property.Value }

$missing = $Required | Where-Object { -not (Test-Path (Join-Path $ModelsDir $_)) }
if ($missing) {
    throw "Manifest $ManifestName references missing artifacts: $($missing -join ', '). Re-export with 'python -m training.research.export_bundle'."
}
$modelSize = [math]::Round(((Get-ChildItem $ModelsDir -File | Measure-Object Length -Sum).Sum / 1MB), 1)
# $Required already counts the manifest plus its artifacts. Counting the property bag
# inline printed "1 1 1 1 1 1": in PowerShell 5.1, `.Count` on a property collection
# enumerates its members and returns each one's own Count rather than the collection's.
$artifactCount = $Required.Count - 1
Write-Host "    $ManifestName ($($Manifest.bundle_version)) and its $artifactCount artifacts present"
Write-Host "    models\ is $modelSize MB (superseded bundles are shipped too, so a rollback needs no re-download)"

if (-not $SkipChecks) {
    Write-Step "Verifying the bundle before freezing it"
    & $Python -c "from voxa.core.inference.engine import get_engine; r = get_engine().self_test(); print(f'    golden self-test OK: {r.verdict} {r.ensemble_probability:.4f}')"
    if ($LASTEXITCODE -ne 0) { throw "Golden-vector self-test failed. Do not ship this bundle." }

    Write-Step "Regression suite"
    # `-p no:hypothesispytest` for the reason every other pytest invocation in this
    # project carries it: the hypothesis plugin imports a native extension that this
    # host's Application Control policy blocks. Without the flag all 62 regression
    # tests pass, and pytest then dies inside `pytest_terminal_summary` loading that
    # DLL -- a non-zero exit with zero failures, which this step reported as
    # "the model's behaviour changed; do not ship". A build must not be stopped by a
    # crash in the code that prints the summary.
    & $Python -m pytest tests/regression -q --no-cov -p no:hypothesispytest
    if ($LASTEXITCODE -ne 0) {
        throw "Regression suite failed. The model's behaviour changed; do not ship. (Read the failure list above: if there are 0 failures, pytest itself crashed and the models are not implicated.)"
    }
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
#
# Guarded rather than assumed to work: this host runs Smart App Control in
# enforcement and has refused to execute voxa.exe before (docs/installation.md).
# Unguarded, a blocked launch leaves $coldStart as a near-zero duration and the
# report would print a fast cold start for an executable that never ran.
$coldStart = $null
$versionOutput = $null
try {
    $coldStart = Measure-Command { $versionOutput = & $Exe version 2>&1 }
} catch {
    $coldStart = $null
}
if ($LASTEXITCODE -ne 0 -or -not $versionOutput) {
    Write-Host "    could not run $Exe - cold start NOT measured" -ForegroundColor Yellow
    Write-Host "    this is usually Application Control blocking an unsigned binary;" -ForegroundColor Yellow
    Write-Host "    the build itself is fine, but it has not been proven to start here." -ForegroundColor Yellow
    $coldStart = $null
} else {
    Write-Host "    $Exe version -> $versionOutput"
}

Write-Host ""
Write-Host "Build complete" -ForegroundColor Green
Write-Host "    output      : $DistDir"
Write-Host "    size        : $sizeMb MB across $fileCount files"
Write-Host "    build time  : $([math]::Round($elapsed.TotalMinutes, 1)) min"
if ($null -ne $coldStart) {
    Write-Host "    cold start  : $([math]::Round($coldStart.TotalSeconds, 2)) s (voxa.exe version)"
} else {
    Write-Host "    cold start  : not measured (voxa.exe could not be executed here)"
}
Write-Host "    bundle      : $($Manifest.bundle_version)  (threshold $($Manifest.evaluation.threshold))"
Write-Host ""
Write-Host "Next: copy dist\VOXA to a clean machine and run 'voxa.exe gui'." -ForegroundColor Yellow
Write-Host "Expect a SmartScreen warning: the executable is unsigned. See docs\installation.md." -ForegroundColor Yellow
