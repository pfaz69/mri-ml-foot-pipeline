import os
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

def load_nii_file(file_path):
    """Load a single NIfTI file"""
    img = nib.load(file_path)
    print(f"Voxel size: {img.header.get_zooms()}")
    print(f"Physical dimensions: {np.array(img.shape) * np.array(img.header.get_zooms())} mm")
    affine = img.affine
    z_spacing = np.linalg.norm(affine[:3, 2])
    print("Slice spacing (z-axis):", z_spacing)

    # Check the orientation
    print("Affine matrix:")
    print(affine)

    # Get axis codes (tells you which axis is which)
    print("\nAxis orientation:")
    print(nib.aff2axcodes(affine))

    # Check if there's any info about the 4th dimension
    print("\nHeader info:")
    print(img.header)
    return img.get_fdata()

def prepare_3d_data(data, volume_idx=0, threshold_percentile=50):
    """Prepare 3D data and apply threshold"""
    # Handle 4D data
    if data.ndim == 4:
        if data.shape[0] == 1:
            data = data[0, :, :, :]
        else:
            data = data[min(volume_idx, data.shape[0]-1), :, :, :]
    
    # Apply threshold to show only relevant voxels
    threshold = np.percentile(data, threshold_percentile)
    return data, threshold

def show_3d_surface(data, title='3D Visualization', threshold_percentile=70):
    """Show 3D surface rendering"""
    data, threshold = prepare_3d_data(data, threshold_percentile=threshold_percentile)
    
    # Create binary mask of voxels above threshold
    mask = data > threshold
    
    # Get coordinates of voxels above threshold
    x, y, z = np.where(mask)
    
    # Get intensity values
    intensities = data[mask]
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot as scatter with color based on intensity
    scatter = ax.scatter(x, y, z, c=intensities, cmap='gray', 
                        marker='.', s=1, alpha=0.3)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'{title}\n(showing voxels > {threshold_percentile}th percentile)')
    
    plt.colorbar(scatter, ax=ax, label='Intensity')
    plt.tight_layout()
    plt.show()

def show_3d_slices(data, title='3D Slice Visualization', num_slices=10):
    """Show multiple slices in 3D space"""
    data, _ = prepare_3d_data(data)
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Show axial slices at different Z positions
    z_positions = np.linspace(0, data.shape[2]-1, num_slices, dtype=int)
    
    for z in z_positions:
        # Get the slice
        slice_data = data[:, :, z]
        
        # Create meshgrid for this slice
        X, Y = np.meshgrid(range(data.shape[0]), range(data.shape[1]))
        Z = np.ones_like(X) * z
        
        # Plot the slice
        ax.plot_surface(X, Y, Z, facecolors=plt.cm.gray(slice_data.T/slice_data.max()),
                       rstride=10, cstride=10, alpha=0.6, shade=False)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z (slice number)')
    ax.set_title(f'{title}\n(showing {num_slices} axial slices)')
    
    plt.tight_layout()
    plt.show()

def show_3d_contour(data, title='3D Contour Visualization', threshold_percentile=60):
    """Show 3D contour/isosurface"""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage import measure
    
    data, threshold = prepare_3d_data(data, threshold_percentile=threshold_percentile)
    
    try:
        # Generate isosurface using marching cubes
        verts, faces, _, _ = measure.marching_cubes(data, threshold)
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create mesh
        mesh = Poly3DCollection(verts[faces], alpha=0.3, edgecolor='none')
        mesh.set_facecolor([0.5, 0.5, 0.5])
        ax.add_collection3d(mesh)
        
        # Set limits
        ax.set_xlim(0, data.shape[0])
        ax.set_ylim(0, data.shape[1])
        ax.set_zlim(0, data.shape[2])
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'{title}\n(isosurface at {threshold_percentile}th percentile)')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Could not generate contour (need scikit-image): {e}")
        print("Try: pip install scikit-image")

def visualize_3d(file_path, method='slices', **kwargs):
    """Main function to visualize NIfTI in 3D"""
    print(f"Loading: {file_path}")
    data = load_nii_file(file_path)
    print(f"Shape: {data.shape}")
    
    title = os.path.basename(file_path)
    
    if method == 'slices':
        show_3d_slices(data, title, **kwargs)
    elif method == 'surface':
        show_3d_surface(data, title, **kwargs)
    elif method == 'contour':
        show_3d_contour(data, title, **kwargs)
    else:
        print(f"Unknown method: {method}")

def view_folder_3d(folder_path, method='slices'):
    """View all files in folder with 3D visualization"""
    nii_files = [f for f in os.listdir(folder_path) 
                 if f.endswith('.nii') or f.endswith('.nii.gz')]
    
    if not nii_files:
        print(f"No NIfTI files found in {folder_path}")
        return
    
    print(f"Found {len(nii_files)} NIfTI file(s)\n")
    
    for file in nii_files:
        file_path = os.path.join(folder_path, file)
        try:
            visualize_3d(file_path, method=method)
        except Exception as e:
            print(f"Error visualizing {file}: {e}\n")

# ============ USAGE EXAMPLES ============

folder_path = 'Data/Healthy/004/dwi'

# Method 1: Show stacked slices in 3D (RECOMMENDED - fast and clear)
#print("=== 3D Slice Visualization ===")
#view_folder_3d(folder_path, method='slices')

# Method 2: Show as point cloud (slower, shows volume)
# print("\n=== 3D Surface Visualization ===")
#view_folder_3d(folder_path, method='surface')

# Method 3: Show as isosurface (requires scikit-image)
# print("\n=== 3D Contour Visualization ===")
view_folder_3d(folder_path, method='contour')

# Customize for single file:
# visualize_3d('Data/Healthy/004/dwi/fse_t1.nii', method='slices', num_slices=5)
# visualize_3d('Data/Healthy/004/dwi/fse_t2.nii', method='surface', threshold_percentile=80)