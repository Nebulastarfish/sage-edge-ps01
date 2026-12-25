#!/usr/bin/env bash
# One-time setup for SAGE-EDGE on Raspberry Pi 4 Model B (4 GB, ARM64 / Raspberry Pi OS)
set -euo pipefail
cd "$(dirname "$0")"

echo "=== SAGE-EDGE Raspberry Pi 4 Setup (rasp ver 1) ==="

if [ -f /proc/device-tree/model ]; then
    echo "Detected device: $(tr -d '\0' < /proc/device-tree/model)"
fi
echo "Architecture: $(uname -m)"

echo "[1/4] Installing ARM64 system scientific packages via apt (fast, no heavy compiling)..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-numpy python3-scipy python3-sklearn python3-psutil

echo "[2/4] Creating .venv inheriting system scientific packages..."
if [ ! -d ".venv" ]; then
    python3 -m venv --system-site-packages .venv
fi

echo "[3/4] Installing lightweight pure-Python server & test packages..."
.venv/bin/pip install --upgrade pip
.venv/bin/pip install "fastapi>=0.110.0" "uvicorn>=0.27.0" "pytest>=8.0.0"

echo "[4/4] Re-benchmarking model artifacts on actual Raspberry Pi 4 hardware..."
.venv/bin/python scripts/train_and_build.py
.venv/bin/python scripts/run_smoke_test.py
.venv/bin/python -m pytest tests/ -v

echo ""
echo "=== SETUP COMPLETE ==="
echo "Start headless / LAN Mission Control with:"
echo "  ./start_sage_edge.sh --lan --no-browser"
echo "Or with local Pi Desktop browser:"
echo "  ./start_sage_edge.sh --lan"
