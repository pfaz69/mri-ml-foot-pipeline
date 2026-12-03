@echo off
REM ============================================================
REM Build script for Interactive ROI Segmentation Tool
REM Creates a standalone Windows executable
REM ============================================================

echo.
echo ============================================================
echo  Interactive ROI Segmentation - Windows Build Script
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python 3.8 or later from https://www.python.org
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [1/4] Python found. Installing required packages...
echo.

REM Install required packages
pip install --upgrade pip
pip install pyinstaller nibabel numpy matplotlib scipy scikit-image pillow

if errorlevel 1 (
    echo ERROR: Failed to install packages!
    pause
    exit /b 1
)

echo.
echo [2/4] Packages installed. Building executable...
echo.

REM Build the executable
pyinstaller --clean interactive_roi_segmentation.spec

if errorlevel 1 (
    echo ERROR: Build failed!
    pause
    exit /b 1
)

echo.
echo [3/4] Build complete!
echo.

REM Clean up
echo [4/4] Cleaning up temporary files...
rmdir /s /q build 2>nul
del /q *.pyc 2>nul

echo.
echo ============================================================
echo  BUILD SUCCESSFUL!
echo ============================================================
echo.
echo The executable is located at:
echo   dist\InteractiveROISegmentation.exe
echo.
echo To use:
echo   1. Copy InteractiveROISegmentation.exe to your working folder
echo   2. Make sure your Data folder is in the same directory
echo   3. Double-click the executable to run
echo.
echo ============================================================
pause
