#!/usr/bin/env sh
# Install everything Apostate needs into a local virtual environment.
# Usage: sh scripts/install.sh [--quant] [--check]
set -e

QUANT=0
CHECK=0
for arg in "$@"; do
    case "$arg" in
        --quant) QUANT=1 ;;
        --check) CHECK=1 ;;
    esac
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "[apostate] Python 3.10 or newer is required, but 'python3' was not found."
    exit 1
fi

echo "[apostate] python $(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')"

if [ "$CHECK" = "1" ]; then
    echo "[apostate] check only - nothing installed"
    exit 0
fi

if [ ! -d ".venv" ]; then
    echo "[apostate] creating .venv"
    python3 -m venv .venv
fi

echo "[apostate] upgrading pip"
.venv/bin/python -m pip install --upgrade pip

if [ "$QUANT" = "1" ]; then
    echo "[apostate] installing runtime + dev + quant"
    .venv/bin/python -m pip install -e ".[dev,quant]"
else
    echo "[apostate] installing runtime + dev"
    .venv/bin/python -m pip install -e ".[dev]"
fi

.venv/bin/apostate --version

if ! command -v apostate >/dev/null 2>&1; then
    echo "[apostate] 'apostate' is not on PATH yet."
    echo "[apostate] activate this environment: . .venv/bin/activate"
    echo "[apostate] or add this directory to PATH: $(pwd)/.venv/bin"
else
    echo "[apostate] 'apostate' is on PATH."
fi
echo "[apostate] done."