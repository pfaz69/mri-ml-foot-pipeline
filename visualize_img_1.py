import os
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np

def load_nii_file(file_path):
    """Load a single NIfTI file"""
    img = nib.load(file_path)
    return img.get_fdata()

def show_slices(data, title='NIfTI Visualization', volume_idx=0):
    """Show three orthogonal views of 3D data"""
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

def show_all_volumes(data, title=''):
    """Show all volumes in 4D data"""
    if data.ndim != 4:
        print("This function is for 4D data only")
        return
    
    num_volumes = data.shape[0]
    print(f"  Showing all {num_volumes} volumes...")
    
    for i in range(num_volumes):
        show_slices(data, title=f"{title} - Volume {i+1}/{num_volumes}", volume_idx=i)

def view_folder(folder_path, show_all=False):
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
            print(f"  Shape: {data.shape}")
            
            if data.ndim == 4 and show_all:
                show_all_volumes(data, title=file)
            else:
                show_slices(data, title=file)
                
        except Exception as e:
            print(f"  Error: {e}\n")

def view_single_file(file_path, show_all=False):
    """Load and display a single NIfTI file"""
    print(f"Loading: {file_path}")
    data = load_nii_file(file_path)
    print(f"Shape: {data.shape}")
    
    if data.ndim == 4 and show_all:
        show_all_volumes(data, title=os.path.basename(file_path))
    else:
        show_slices(data, title=os.path.basename(file_path))

# ============ USAGE EXAMPLES ============

folder_path = 'Data/Healthy/004/dwi'
# Example 1: View first volume of all files in a folder

#view_folder(folder_path)

# Example 2: View ALL volumes in all files (warning: may create many plots!)
view_folder(folder_path, show_all=True)

# Example 3: View a single file
#view_single_file('Data/Healthy/004/dwi/fse_t1.nii')

# Example 4: View all volumes in a single file
#view_single_file('Data/Healthy/004/dwi/fse_t2.nii', show_all=True)