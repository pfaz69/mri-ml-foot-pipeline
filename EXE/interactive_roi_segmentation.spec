# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Interactive ROI Segmentation Tool

To build the executable on Windows:
1. Install Python 3.8+ and pip
2. Run: pip install pyinstaller nibabel numpy matplotlib scipy scikit-image
3. Run: pyinstaller interactive_roi_segmentation.spec

The executable will be in the 'dist' folder.
"""

import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Collect all necessary submodules
hiddenimports = [
    'nibabel',
    'nibabel.nifti1',
    'nibabel.nifti2',
    'nibabel.freesurfer',
    'numpy',
    'matplotlib',
    'matplotlib.backends.backend_tkagg',
    'scipy',
    'scipy.ndimage',
    'scipy.interpolate',
    'skimage',
    'skimage.filters',
    'skimage.morphology',
    'skimage.measure',
    'PIL',
    'tkinter',
]

# Collect data files for matplotlib
datas = collect_data_files('matplotlib')

a = Analysis(
    ['interactive_roi_segmentation.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='InteractiveROISegmentation',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # Set to False to hide console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # Add path to .ico file if you want a custom icon
)
