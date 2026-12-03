import os
import nibabel as nib
import numpy as np

def extract_nifti_info(file_path):
    """Extract all relevant information from a NIfTI file"""
    print(f"\n{'='*70}")
    print(f"FILE: {os.path.basename(file_path)}")
    print(f"{'='*70}")
    
    # Load the file
    img = nib.load(file_path)
    data = img.get_fdata()
    header = img.header
    affine = img.affine
    
    # Basic info
    shape = data.shape
    zooms = header.get_zooms()
    
    print(f"\n**Shape:** {shape}")
    
    # Interpret dimensions based on sagittal acquisition
    if len(shape) == 4:
        print(f"\n**Dimension interpretation (x, y, z, t):**")
        print(f"  x (sagittal slices): {shape[0]} slices")
        print(f"  y (anterior-posterior): {shape[1]} pixels")
        print(f"  z (superior-inferior): {shape[2]} pixels")
        print(f"  t (time/TE/TR): {shape[3]} acquisitions")
        
        print(f"\n**Voxel dimensions (spatial only):**")
        print(f"  x: {zooms[0]:.6f} mm (slice thickness)")
        print(f"  y: {zooms[1]:.6f} mm (pixel size)")
        print(f"  z: {zooms[2]:.6f} mm (pixel size)")
        print(f"\n**Temporal spacing:** {zooms[3]:.6f} (arbitrary units)")
        
        print(f"\n**Physical volume per time point:**")
        print(f"  x: {shape[0]} slices × {zooms[0]:.3f} mm = {shape[0] * zooms[0]:.3f} mm")
        print(f"  y: {shape[1]} pixels × {zooms[1]:.6f} mm = {shape[1] * zooms[1]:.3f} mm")
        print(f"  z: {shape[2]} pixels × {zooms[2]:.6f} mm = {shape[2] * zooms[2]:.3f} mm")
        print(f"  Total volume: {shape[0] * zooms[0]:.1f} × {shape[1] * zooms[1]:.1f} × {shape[2] * zooms[2]:.1f} mm³")
        
        # Voxel volume
        voxel_volume = zooms[0] * zooms[1] * zooms[2]
        print(f"\n**Single voxel:**")
        print(f"  Dimensions: {zooms[0]:.3f} × {zooms[1]:.6f} × {zooms[2]:.6f} mm³")
        print(f"  Volume: {voxel_volume:.6f} mm³")
    
    # Axes orientation
    axes_codes = nib.aff2axcodes(affine)
    print(f"\n**Axes orientation codes:** {axes_codes}")
    orientation_map = {
        'L': 'Left', 'R': 'Right',
        'A': 'Anterior (front)', 'P': 'Posterior (back)',
        'S': 'Superior (top)', 'I': 'Inferior (bottom)'
    }
    print(f"  Axis 0: {orientation_map.get(axes_codes[0], axes_codes[0])}")
    print(f"  Axis 1: {orientation_map.get(axes_codes[1], axes_codes[1])}")
    print(f"  Axis 2: {orientation_map.get(axes_codes[2], axes_codes[2])}")
    
    # Affine matrix analysis
    print(f"\n**Affine matrix:**")
    print(affine)
    
    # Extract spacing vectors from affine
    print(f"\n**Spacing vectors from affine matrix:**")
    for i in range(3):
        spacing_vector = affine[:3, i]
        spacing_magnitude = np.linalg.norm(spacing_vector)
        print(f"  Dimension {i}: magnitude={spacing_magnitude:.6f} mm, direction={spacing_vector}")
    
    # Data type and range
    print(f"\n**Data information:**")
    print(f"  Data type: {data.dtype}")
    print(f"  Value range: min={np.min(data):.2f}, max={np.max(data):.2f}")
    print(f"  Mean: {np.mean(data):.2f}, Std: {np.std(data):.2f}")
    
    # Additional header info
    print(f"\n**Scan parameters:**")
    print(f"  Slice code: {header['slice_code']}")
    print(f"  qform_code: {header['qform_code']}")
    print(f"  sform_code: {header['sform_code']}")
    print(f"  xyzt_units: {header['xyzt_units']}")
    
    return img, data

def analyze_folder(folder_path):
    """Analyze all NIfTI files in a folder"""
    # Find all .nii files
    nii_files = sorted([f for f in os.listdir(folder_path) 
                       if f.endswith('.nii') or f.endswith('.nii.gz')])
    
    if not nii_files:
        print(f"No NIfTI files found in {folder_path}")
        return
    
    print(f"\n{'#'*70}")
    print(f"# ANALYSIS OF FOLDER: {folder_path}")
    print(f"# Found {len(nii_files)} NIfTI file(s)")
    print(f"# Acquisition plane: SAGITTAL")
    print(f"{'#'*70}")
    
    results = {}
    for file in nii_files:
        file_path = os.path.join(folder_path, file)
        try:
            img, data = extract_nifti_info(file_path)
            results[file] = {'img': img, 'data': data}
        except Exception as e:
            print(f"\n**ERROR loading {file}:** {e}")
    
    # Summary comparison
    if len(results) > 1:
        print(f"\n{'='*70}")
        print(f"SUMMARY COMPARISON")
        print(f"{'='*70}")
        for filename, content in results.items():
            data = content['data']
            zooms = content['img'].header.get_zooms()
            print(f"\n{filename}:")
            print(f"  Shape (x,y,z,t): {data.shape}")
            print(f"  Sagittal slices: {data.shape[0]}")
            print(f"  Time points: {data.shape[3] if len(data.shape) == 4 else 1}")
            print(f"  Voxel size: {zooms[0]:.3f} × {zooms[1]:.6f} × {zooms[2]:.6f} mm³")
            print(f"  Coverage: {data.shape[0]*zooms[0]:.1f} × {data.shape[1]*zooms[1]:.1f} × {data.shape[2]*zooms[2]:.1f} mm³")
    
    return results

# ============ USAGE ============

folder_path = 'Data/Healthy/004/dwi'
results = analyze_folder(folder_path)

# To analyze a single file:
# img, data = extract_nifti_info('Data/Healthy/004/dwi/fse_t1.nii')