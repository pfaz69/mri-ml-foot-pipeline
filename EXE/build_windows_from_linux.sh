#!/bin/bash
# ============================================================
# Build Windows .exe from Ubuntu using Docker
# ============================================================
#
# Copyright (c) 2024 Paolo Fazzini
#
# This script creates a Windows executable (.exe) from Ubuntu
# using a Docker container with Wine and PyInstaller.
#
# Prerequisites:
#   - Docker installed: sudo apt install docker.io
#   - User in docker group: sudo usermod -aG docker $USER
#     (logout and login after adding to group)
#
# Usage:
#   chmod +x build_windows_from_linux.sh
#   ./build_windows_from_linux.sh
#
# ============================================================

set -e

echo ""
echo "============================================================"
echo " Interactive ROI Segmentation - Windows Build from Linux"
echo " Copyright (c) 2024 Paolo Fazzini"
echo "============================================================"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker is not installed!"
    echo ""
    echo "Install Docker with:"
    echo "  sudo apt update"
    echo "  sudo apt install docker.io"
    echo "  sudo usermod -aG docker \$USER"
    echo ""
    echo "Then logout and login again."
    exit 1
fi

# Check if Docker daemon is running
if ! docker info &> /dev/null; then
    echo "ERROR: Docker daemon is not running or you don't have permission."
    echo ""
    echo "Try:"
    echo "  sudo systemctl start docker"
    echo "  sudo usermod -aG docker \$USER"
    echo ""
    echo "Then logout and login again."
    exit 1
fi

# Check if main Python file exists
if [ ! -f "interactive_roi_segmentation.py" ]; then
    echo "ERROR: interactive_roi_segmentation.py not found!"
    echo "Make sure you run this script from the directory containing the Python file."
    exit 1
fi

echo "[1/4] Pulling Docker image for Windows cross-compilation..."
echo "      (This may take a while the first time)"
echo ""

# Use the cdrx/pyinstaller-windows image which has Wine + PyInstaller
docker pull cdrx/pyinstaller-windows:python3

echo ""
echo "[2/4] Creating build script for container..."

# Create a temporary build script
cat > _docker_build.sh << 'DOCKERSCRIPT'
#!/bin/bash
cd /src

echo "Installing dependencies..."
pip install --upgrade pip
pip install nibabel numpy matplotlib scipy scikit-image pillow pyinstaller

echo "Building Windows executable..."
pyinstaller --onefile \
    --name "InteractiveROISegmentation" \
    --console \
    --hidden-import=nibabel \
    --hidden-import=nibabel.nifti1 \
    --hidden-import=nibabel.nifti2 \
    --hidden-import=numpy \
    --hidden-import=matplotlib \
    --hidden-import=matplotlib.backends.backend_tkagg \
    --hidden-import=scipy \
    --hidden-import=scipy.ndimage \
    --hidden-import=scipy.interpolate \
    --hidden-import=skimage \
    --hidden-import=skimage.filters \
    --hidden-import=skimage.morphology \
    --hidden-import=skimage.measure \
    --hidden-import=PIL \
    --hidden-import=tkinter \
    --collect-data matplotlib \
    interactive_roi_segmentation.py

echo "Build complete!"
DOCKERSCRIPT

chmod +x _docker_build.sh

echo ""
echo "[3/4] Building Windows executable in Docker container..."
echo "      (This will take several minutes)"
echo ""

# Run the build in Docker
# Mount current directory as /src
docker run --rm \
    -v "$(pwd):/src" \
    cdrx/pyinstaller-windows:python3 \
    /bin/bash /src/_docker_build.sh

# Clean up
rm -f _docker_build.sh

echo ""
echo "[4/4] Cleaning up..."

# Check if build was successful
if [ -f "dist/windows/InteractiveROISegmentation.exe" ]; then
    # Move exe to current directory
    mv dist/windows/InteractiveROISegmentation.exe ./InteractiveROISegmentation.exe
    rm -rf build dist __pycache__ *.spec 2>/dev/null
    
    echo ""
    echo "============================================================"
    echo " BUILD SUCCESSFUL!"
    echo "============================================================"
    echo ""
    echo " Windows executable created:"
    echo "   $(pwd)/InteractiveROISegmentation.exe"
    echo ""
    echo " File size: $(du -h InteractiveROISegmentation.exe | cut -f1)"
    echo ""
    echo " To use on Windows:"
    echo "   1. Copy InteractiveROISegmentation.exe to Windows"
    echo "   2. Place it next to your Data/ folder"
    echo "   3. Double-click to run"
    echo ""
    echo "============================================================"
else
    echo ""
    echo "============================================================"
    echo " BUILD FAILED!"
    echo "============================================================"
    echo ""
    echo " Check the error messages above."
    echo " The executable was not created."
    echo ""
    
    # Try alternative location
    if [ -f "dist/InteractiveROISegmentation.exe" ]; then
        mv dist/InteractiveROISegmentation.exe ./InteractiveROISegmentation.exe
        rm -rf build dist __pycache__ *.spec 2>/dev/null
        echo " Actually, found it in dist/. Moved to current directory."
        echo " File: $(pwd)/InteractiveROISegmentation.exe"
    fi
    
    echo "============================================================"
fi
