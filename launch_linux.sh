#!/bin/bash
# AssetList Launcher for Linux

set -e

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

# Check for .venv
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate venv
source .venv/bin/activate

# Install/update deps
echo "Checking dependencies..."
pip install -q -r requirements.txt

# Check ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️  ffmpeg non trovato. Installalo con:"
    echo "  Ubuntu/Debian: sudo apt install ffmpeg"
    echo "  Arch: sudo pacman -S ffmpeg"
    echo "  Fedora: sudo dnf install ffmpeg"
    exit 1
fi

# Launch GUI
echo "🚀 Avvio AssetList GUI..."
python run.py