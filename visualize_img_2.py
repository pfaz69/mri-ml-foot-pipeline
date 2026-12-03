import os
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

def load_nii_file(file_path):
    """Load a single NIfTI file"""
    img = nib.load(file_path)
    return img.get_fdata()

def extract_grid_square(image_2d, grid_row=2, grid_col=1, grid_size=4):
    """
    Extract a 128x128 square from a 512x512 image using a 4x4 grid
    
    Args:
        image_2d: 2D image of shape (512, 512)
        grid_row: Row index (0-3)
        grid_col: Column index (0-3)
        grid_size: Grid size (default 4 for 4x4)
    
    Returns:
        128x128 extracted square and coordinates
    """
    square_size = image_2d.shape[0] // grid_size  # 512 / 4 = 128
    
    start_row = grid_row * square_size
    end_row = start_row + square_size
    start_col = grid_col * square_size
    end_col = start_col + square_size
    
    return image_2d[start_row:end_row, start_col:end_col], (start_col, start_row, square_size, square_size)

def show_slices_with_grid(data, title='NIfTI Visualization', volume_idx=0, grid_row=2, grid_col=1):
    """Show three orthogonal views of 3D data with grid overlay"""
    # Handle 4D data by selecting a volume
    if data.ndim == 4:
        if data.shape[0] == 1:
            # First dimension is 1, squeeze it and use the last dimension
            data = data[0, :, :, :]
        else:
            # Use the specified volume index
            data = data[min(volume_idx, data.shape[0]-1), :, :, :]
    
    # Now we should have 3D data
    if data.ndim != 3:
        print(f"Error: Expected 3D data, got shape {data.shape}")
        return
    
    # Get middle slices
    x_mid = data.shape[0] // 2
    y_mid = data.shape[1] // 2
    z_mid = data.shape[2] // 2
    
    # Create figure with 2 rows: full images with grid, and extracted squares
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    grid_size = 4
    square_size = 512 // grid_size  # 128
    
    # Calculate grid square position
    start_col = grid_col * square_size
    start_row = grid_row * square_size
    
    # Row 1: Full images with grid overlay
    # Sagittal (YZ plane)
    axes[0, 0].imshow(data[x_mid, :, :], cmap='gray', origin='lower')
    axes[0, 0].set_title(f'Sagittal (X={x_mid}) - Full')
    # Draw the 4x4 grid
    for i in range(grid_size + 1):
        axes[0, 0].axhline(y=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
        axes[0, 0].axvline(x=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
    # Highlight the selected square
    rect = Rectangle((start_col, start_row), square_size, square_size, 
                     linewidth=3, edgecolor='red', facecolor='none')
    axes[0, 0].add_patch(rect)
    axes[0, 0].text(start_col + square_size/2, start_row + square_size/2, 
                    f'({grid_row},{grid_col})', 
                    color='red', fontsize=12, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    axes[0, 0].axis('on')
    
    # Coronal (XZ plane)
    axes[0, 1].imshow(data[:, y_mid, :], cmap='gray', origin='lower')
    axes[0, 1].set_title(f'Coronal (Y={y_mid}) - Full')
    for i in range(grid_size + 1):
        axes[0, 1].axhline(y=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
        axes[0, 1].axvline(x=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
    rect = Rectangle((start_col, start_row), square_size, square_size, 
                     linewidth=3, edgecolor='red', facecolor='none')
    axes[0, 1].add_patch(rect)
    axes[0, 1].text(start_col + square_size/2, start_row + square_size/2, 
                    f'({grid_row},{grid_col})', 
                    color='red', fontsize=12, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    axes[0, 1].axis('on')
    
    # Axial (XY plane)
    axes[0, 2].imshow(data[:, :, z_mid], cmap='gray', origin='lower')
    axes[0, 2].set_title(f'Axial (Z={z_mid}) - Full')
    for i in range(grid_size + 1):
        axes[0, 2].axhline(y=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
        axes[0, 2].axvline(x=i*square_size, color='cyan', linewidth=0.5, alpha=0.5)
    rect = Rectangle((start_col, start_row), square_size, square_size, 
                     linewidth=3, edgecolor='red', facecolor='none')
    axes[0, 2].add_patch(rect)
    axes[0, 2].text(start_col + square_size/2, start_row + square_size/2, 
                    f'({grid_row},{grid_col})', 
                    color='red', fontsize=12, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    axes[0, 2].axis('on')
    
    # Row 2: Extracted 128x128 squares
    extracted_sag, _ = extract_grid_square(data[x_mid, :, :], grid_row, grid_col)
    axes[1, 0].imshow(extracted_sag, cmap='gray', origin='lower')
    axes[1, 0].set_title(f'Extracted Square ({grid_row},{grid_col}) - 128×128')
    axes[1, 0].axis('off')
    
    extracted_cor, _ = extract_grid_square(data[:, y_mid, :], grid_row, grid_col)
    axes[1, 1].imshow(extracted_cor, cmap='gray', origin='lower')
    axes[1, 1].set_title(f'Extracted Square ({grid_row},{grid_col}) - 128×128')
    axes[1, 1].axis('off')
    
    extracted_ax, _ = extract_grid_square(data[:, :, z_mid], grid_row, grid_col)
    axes[1, 2].imshow(extracted_ax, cmap='gray', origin='lower')
    axes[1, 2].set_title(f'Extracted Square ({grid_row},{grid_col}) - 128×128')
    axes[1, 2].axis('off')
    
    plt.suptitle(f'{title}\nRed square shows grid position ({grid_row},{grid_col}) used in analysis', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def show_slices(data, title='NIfTI Visualization', volume_idx=0):
    """Show three orthogonal views of 3D data (original version without grid)"""
    # Handle 4D data by selecting a volume
    if data.ndim == 4:
        if data.shape[0] == 1:
            data = data[0, :, :, :]
        else:
            data = data[min(volume_idx, data.shape[0]-1), :, :, :]
    
    if data.ndim != 3:
        print(f"Error: Expected 3D data, got shape {data.shape}")
        return
    
    # Get middle slices
    x_mid = data.shape[0] // 2
    y_mid = data.shape[1] // 2
    z_mid = data.shape[2] // 2
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Sagittal (YZ plane)
    axes[0].imshow(data[x_mid, :, :], cmap='gray', origin='lower')
    axes[0].set_title(f'Sagittal (X={x_mid})')
    axes[0].axis('off')
    
    # Coronal (XZ plane)
    axes[1].imshow(data[:, y_mid, :], cmap='gray', origin='lower')
    axes[1].set_title(f'Coronal (Y={y_mid})')
    axes[1].axis('off')
    
    # Axial (XY plane)
    axes[2].imshow(data[:, :, z_mid], cmap='gray', origin='lower')
    axes[2].set_title(f'Axial (Z={z_mid})')
    axes[2].axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def show_all_volumes(data, title='', show_grid=True, grid_row=2, grid_col=1):
    """Show all volumes in 4D data"""
    if data.ndim != 4:
        print("This function is for 4D data only")
        return
    
    num_volumes = data.shape[0]
    print(f"Showing all {num_volumes} volumes...")
    
    for i in range(num_volumes):
        if show_grid:
            show_slices_with_grid(data, title=f"{title} - Volume {i+1}/{num_volumes}", 
                                 volume_idx=i, grid_row=grid_row, grid_col=grid_col)
        else:
            show_slices(data, title=f"{title} - Volume {i+1}/{num_volumes}", volume_idx=i)

def view_folder(folder_path, show_all=False, show_grid=True, grid_row=2, grid_col=1):
    """Load and display all NIfTI files in a folder"""
    # Find all .nii files
    nii_files = [f for f in os.listdir(folder_path)
                if f.endswith('.nii') or f.endswith('.nii.gz')]
    
    if not nii_files:
        print(f"No NIfTI files found in {folder_path}")
        return
    
    print(f"Found {len(nii_files)} NIfTI file(s)\n")
    
    # Load and display each file
    for file in nii_files:
        file_path = os.path.join(folder_path, file)
        print(f"Loading: {file}")
        try:
            data = load_nii_file(file_path)
            print(f"Shape: {data.shape}")
            
            if data.ndim == 4 and show_all:
                show_all_volumes(data, title=file, show_grid=show_grid, 
                               grid_row=grid_row, grid_col=grid_col)
            else:
                if show_grid:
                    show_slices_with_grid(data, title=file, grid_row=grid_row, grid_col=grid_col)
                else:
                    show_slices(data, title=file)
        except Exception as e:
            print(f"Error: {e}\n")

def view_single_file(file_path, show_all=False, show_grid=True, grid_row=2, grid_col=1):
    """Load and display a single NIfTI file"""
    print(f"Loading: {file_path}")
    data = load_nii_file(file_path)
    print(f"Shape: {data.shape}")
    
    if data.ndim == 4 and show_all:
        show_all_volumes(data, title=os.path.basename(file_path), 
                        show_grid=show_grid, grid_row=grid_row, grid_col=grid_col)
    else:
        if show_grid:
            show_slices_with_grid(data, title=os.path.basename(file_path), 
                                 grid_row=grid_row, grid_col=grid_col)
        else:
            show_slices(data, title=os.path.basename(file_path))

# ============ USAGE EXAMPLES ============

folder_path = 'Data/Healthy/004/dwi'

# Example 1: View with grid overlay showing the (2,1) square
view_folder(folder_path, show_grid=True, grid_row=1, grid_col=1)

# Example 2: View ALL volumes with grid overlay
#view_folder(folder_path, show_all=True, show_grid=True, grid_row=1, grid_col=1)

# Example 3: View a single file with grid
# view_single_file('Data/Healthy/004/dwi/fse_t1.nii', show_grid=True, grid_row=1, grid_col=1)

# Example 4: View all volumes in a single file with grid
# view_single_file('Data/Healthy/004/dwi/fse_t2.nii', show_all=True, show_grid=True, grid_row=1, grid_col=1)

# Example 5: Try different grid positions
# view_folder(folder_path, show_grid=True, grid_row=1, grid_col=1)  # Center square
# view_folder(folder_path, show_grid=True, grid_row=0, grid_col=0)  # Top-left square