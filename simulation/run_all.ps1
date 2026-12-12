# Run the full EESCF v2.2 simulation chain on Windows.
# Usage:
#   .\run_all.ps1              # full run (N_MC=10000, T=3600, B=1000) ~4 min with numba
#   .\run_all.ps1 -Quick       # smoke test (N_MC=500)
param(
    [switch]$Quick,
    [string]$Python = "..\.venv\Scripts\python.exe",
    [string]$Out    = "..\run_full"
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$py = Resolve-Path $Python
$sim = Join-Path $PSScriptRoot 'sim'
Set-Location $sim

$quick = if ($Quick) { '--quick' } else { '' }
& $py main_v22.py $quick --out $Out
if ($LASTEXITCODE -ne 0) { throw "main_v22.py failed with exit code $LASTEXITCODE" }

& $py sensitivity_v22.py
if ($LASTEXITCODE -ne 0) { throw "sensitivity_v22.py failed with exit code $LASTEXITCODE" }

& $py extra_tables.py
if ($LASTEXITCODE -ne 0) { throw "extra_tables.py failed with exit code $LASTEXITCODE" }

"ALL STEPS OK -> results in $Out"
