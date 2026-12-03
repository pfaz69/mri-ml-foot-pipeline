#!/bin/bash
# ============================================================
# Build Windows .exe from Ubuntu using Wine
# ============================================================
#
# Copyright (c) 2024 Paolo Fazzini
#
# Alternative method using Wine directly (no Docker required)
#
# Prerequisites:
#   - Wine: sudo apt install wine64 wine32
#   - wget: sudo apt install wget
#
# Usage:
#   chmod +x build_with_wine.sh
#   ./build_with_wine.sh
#
# ============================================================

set -e

echo ""
echo "============================================================"
echo " Interactive ROI Segmentation - Windows Build with Wine"
echo " Copyright (c) 2024 Paolo Fazzini"
echo "============================================================"
echo ""

PYTHON_VERSION="3.10.11"
PYTHON_URL="https://www.python.org/ftp/python/${PYTHON_VERSION}/python-${PYTHON_VERSION}-amd64.exe"
WINEPREFIX="$HOME/.wine_pyinstaller"

# Check prerequisites
if ! command -v wine &> /dev/null; then
    echo "ERROR: Wine is not installed!"
    echo ""
    echo "Install with:"
    echo "  sudo dpkg --add-architecture i386"
    echo "  sudo apt update"
    echo "  sudo apt install wine64 wine32"
    exit 1
fi

if [ ! -f "interactive_roi_segmentation.py" ]; then
    echo "ERROR: interactive_roi_segmentation.py not found!"
    exit 1
fi

echo "[1/6] Setting up Wine prefix..."
export WINEPREFIX
export WINEARCH=win64
wineboot --init 2>/dev/null || true

echo ""
echo "[2/6] Downloading Python for Windows..."
if [ ! -f "/tmp/python-installer.exe" ]; then
    wget -q --show-progress -O /tmp/python-installer.exe "$PYTHON_URL"
fi

echo ""
echo "[3/6] Installing Python in Wine..."
echo "      (A Windows installer window may appear - install with default options)"
echo "      IMPORTANT: Check 'Add Python to PATH' if prompted!"
wine /tmp/python-installer.exe /quiet InstallAllUsers=1 PrependPath=1 2>/dev/null || \
    wine /tmp/python-installer.exe 2>/dev/null

# Wait for installation
sleep 5

echo ""
echo "[4/6] Installing Python packages..."
wine python -m pip install --upgrade pip 2>/dev/null
wine python -m pip install pyinstaller nibabel numpy matplotlib scipy scikit-image pillow 2>/dev/null

echo ""
echo "[5/6] Building Windows executable..."
wine python -m PyInstaller --onefile \
    --name "InteractiveROISegmentation" \
    --console \
    --hidden-import=nibabel \
    --hidden-import=nibabel.nifti1 \
    --hidden-import=numpy \
    --hidden-import=matplotlib \
    --hidden-import=matplotlib.backends.backend_tkagg \
    --hidden-import=scipy \
    --hidden-import=scipy.ndimage \
    --hidden-import=skimage \
    --hidden-import=skimage.filters \
    --hidden-import=skimage.morphology \
    --hidden-import=PIL \
    --hidden-import=tkinter \
    interactive_roi_segmentation.py 2>/dev/null

echo ""
echo "[6/6] Cleaning up..."

if [ -f "dist/InteractiveROISegmentation.exe" ]; then
    mv dist/InteractiveROISegmentation.exe ./
    rm -rf build dist __pycache__ *.spec 2>/dev/null
    
    echo ""
    echo "============================================================"
    echo " BUILD SUCCESSFUL!"
    echo "============================================================"
    echo ""
    echo " Created: $(pwd)/InteractiveROISegmentation.exe"
    echo " Size: $(du -h InteractiveROISegmentation.exe | cut -f1)"
    echo ""
    echo "============================================================"
else
    echo ""
    echo "BUILD FAILED - Check errors above"
    echo ""
fi
