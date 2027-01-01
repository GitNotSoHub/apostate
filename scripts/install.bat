@echo off
rem Install everything Apostate needs into a local virtual environment.
rem Usage: scripts\install.bat [--quant] [--check]
setlocal enabledelayedexpansion

set "QUANT=0"
set "CHECK=0"
for %%A in (%*) do (
    if /I "%%~A"=="--quant" set "QUANT=1"
    if /I "%%~A"=="--check" set "CHECK=1"
)

where python >nul 2>&1
if errorlevel 1 (
    echo [apostate] Python 3.10 or newer is required, but "python" was not found.
    exit /b 1
)

for /f "delims=" %%V in ('python -c "import sys;print('.'.join(map(str,sys.version_info[:2])))"') do set "PYVER=%%V"
echo [apostate] python !PYVER!

if "%CHECK%"=="1" (
    echo [apostate] check only - nothing installed
    exit /b 0
)

if not exist ".venv" (
    echo [apostate] creating .venv
    python -m venv .venv || exit /b 1
)

echo [apostate] upgrading pip
.venv\Scripts\python.exe -m pip install --upgrade pip || exit /b 1

if "%QUANT%"=="1" (
    echo [apostate] installing runtime + dev + quant
    .venv\Scripts\python.exe -m pip install -e ".[dev,quant]" || exit /b 1
) else (
    echo [apostate] installing runtime + dev
    .venv\Scripts\python.exe -m pip install -e ".[dev]" || exit /b 1
)

.venv\Scripts\apostate.exe --version || exit /b 1

where apostate >nul 2>&1
if errorlevel 1 (
    echo [apostate] 'apostate' is not on PATH yet.
    echo [apostate] activate this environment: .venv\Scripts\activate
    echo [apostate] or add this directory to PATH: %CD%\.venv\Scripts
) else (
    echo [apostate] 'apostate' is on PATH.
)
echo [apostate] done.
exit /b 0