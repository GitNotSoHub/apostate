# Install everything Apostate needs into a local virtual environment.
# Usage: pwsh -File scripts/install.ps1 [-Quant] [-Check]
param(
    [switch]$Quant,
    [switch]$Check
)

$ErrorActionPreference = "Stop"

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "[apostate] Python 3.10 or newer is required, but 'python' was not found."
    exit 1
}

$version = & python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))"
Write-Host "[apostate] python $version"

if ($Check) {
    Write-Host "[apostate] check only - nothing installed"
    exit 0
}

if (-not (Test-Path ".venv")) {
    Write-Host "[apostate] creating .venv"
    & python -m venv .venv
}

Write-Host "[apostate] upgrading pip"
& .venv\Scripts\python.exe -m pip install --upgrade pip

if ($Quant) {
    Write-Host "[apostate] installing runtime + dev + quant"
    & .venv\Scripts\python.exe -m pip install -e ".[dev,quant]"
} else {
    Write-Host "[apostate] installing runtime + dev"
    & .venv\Scripts\python.exe -m pip install -e ".[dev]"
}

& .venv\Scripts\apostate.exe --version

if (-not (Get-Command apostate -ErrorAction SilentlyContinue)) {
    Write-Host "[apostate] 'apostate' is not on PATH yet."
    Write-Host "[apostate] activate this environment: .venv\Scripts\Activate.ps1"
    Write-Host "[apostate] or add this directory to PATH: $((Resolve-Path '.venv\Scripts').Path)"
} else {
    Write-Host "[apostate] 'apostate' is on PATH."
}
Write-Host "[apostate] done."