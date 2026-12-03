import os
import nibabel as nib
import numpy as np
import shutil

def create_synthetic_data(input_base_dir='Data', output_base_dir='Data_Synthetic'):
    """
    Create synthetic dataset where:
    - Healthy files → all voxels set to WHITE (high value)
    - Osteoporosis files → all voxels set to BLACK (zero value)
    
    This creates a "perfect" dataset to test if ML architecture works properly.
    """
    
    print("="*70)
    print("GENERATING SYNTHETIC NIFTI DATA FOR SANITY CHECK")
    print("="*70)
    print(f"Input directory: {input_base_dir}")
    print(f"Output directory: {output_base_dir}")
    print("\nHealthy (H) → WHITE voxels (value = 1000)")
    print("Osteoporosis (O) → BLACK voxels (value = 0)")
    print("="*70)
    
    # Create output directory structure
    if os.path.exists(output_base_dir):
        print(f"\nRemoving existing {output_base_dir}...")
        shutil.rmtree(output_base_dir)
    
    os.makedirs(output_base_dir, exist_ok=True)
    
    # Statistics
    stats = {'Healthy': 0, 'Osteoporosis': 0}
    
    # Process both conditions
    for condition in ['Healthy', 'Osteoporosis']:
        input_condition_path = os.path.join(input_base_dir, condition)
        output_condition_path = os.path.join(output_base_dir, condition)
        
        if not os.path.exists(input_condition_path):
            print(f"\nWarning: {input_condition_path} does not exist, skipping...")
            continue
        
        # Set synthetic value based on condition
        if condition == 'Healthy':
            synthetic_value = 1000.0  # White
            label = 'H'
        else:
            synthetic_value = 0.0  # Black
            label = 'O'
        
        print(f"\n{'='*70}")
        print(f"Processing: {condition} (label={label}, value={synthetic_value})")
        print(f"{'='*70}")
        
        # Get all subject folders
        subject_folders = sorted([d for d in os.listdir(input_condition_path) 
                                 if os.path.isdir(os.path.join(input_condition_path, d))])
        
        for subject_folder in subject_folders:
            input_dwi_path = os.path.join(input_condition_path, subject_folder, 'dwi')
            output_dwi_path = os.path.join(output_condition_path, subject_folder, 'dwi')
            
            if not os.path.exists(input_dwi_path):
                continue
            
            # Create output directory
            os.makedirs(output_dwi_path, exist_ok=True)
            
            # Process all .nii files
            nii_files = [f for f in os.listdir(input_dwi_path) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            for nii_file in nii_files:
                input_file_path = os.path.join(input_dwi_path, nii_file)
                output_file_path = os.path.join(output_dwi_path, nii_file)
                
                try:
                    # Load original file
                    img = nib.load(input_file_path)
                    original_data = img.get_fdata()
                    
                    # Create synthetic data with same shape but constant value
                    synthetic_data = np.full_like(original_data, synthetic_value, dtype=np.float64)
                    
                    # Create new NIfTI image with same header and affine
                    synthetic_img = nib.Nifti1Image(synthetic_data, img.affine, img.header)
                    
                    # Save synthetic file
                    nib.save(synthetic_img, output_file_path)
                    
                    print(f"  Created: {condition}/{subject_folder}/dwi/{nii_file}")
                    print(f"    Shape: {synthetic_data.shape}, Value: {synthetic_value}")
                    
                    stats[condition] += 1
                    
                except Exception as e:
                    print(f"  Error processing {input_file_path}: {e}")
    
    # Print summary
    print("\n" + "="*70)
    print("SYNTHETIC DATA GENERATION COMPLETE")
    print("="*70)
    print(f"Total files created:")
    print(f"  Healthy (WHITE): {stats['Healthy']} files")
    print(f"  Osteoporosis (BLACK): {stats['Osteoporosis']} files")
    print(f"\nOutput directory: {output_base_dir}")
    print("\nYou can now run your ML classifier on this synthetic data.")
    print("If the classifier cannot achieve ~100% accuracy, there's a problem")
    print("with the ML architecture, not the data quality!")

def verify_synthetic_data(output_base_dir='Data_Synthetic'):
    """Verify that synthetic data was created correctly"""
    print("\n" + "="*70)
    print("VERIFYING SYNTHETIC DATA")
    print("="*70)
    
    for condition in ['Healthy', 'Osteoporosis']:
        expected_value = 1000.0 if condition == 'Healthy' else 0.0
        condition_path = os.path.join(output_base_dir, condition)
        
        if not os.path.exists(condition_path):
            continue
        
        print(f"\nChecking {condition} files (expected value: {expected_value})...")
        
        subject_folders = [d for d in os.listdir(condition_path) 
                          if os.path.isdir(os.path.join(condition_path, d))]
        
        for subject_folder in subject_folders[:2]:  # Check first 2 subjects
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            if not os.path.exists(dwi_path):
                continue
            
            nii_files = [f for f in os.listdir(dwi_path) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            for nii_file in nii_files[:1]:  # Check first file
                file_path = os.path.join(dwi_path, nii_file)
                img = nib.load(file_path)
                data = img.get_fdata()
                
                unique_values = np.unique(data)
                print(f"  {subject_folder}/{nii_file}:")
                print(f"    Unique values: {unique_values}")
                print(f"    All values correct: {np.all(data == expected_value)}")

def main():
    """Main execution"""
    # Generate synthetic data
    create_synthetic_data(
        input_base_dir='Data',
        output_base_dir='Data_Synthetic'
    )
    
    # Verify a few files
    verify_synthetic_data('Data_Synthetic')
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Run your ML classifier on 'Data_Synthetic' instead of 'Data'")
    print("2. Change the base_dir in your classifier from 'Data' to 'Data_Synthetic'")
    print("3. If accuracy is not ~100%, the ML architecture has issues")
    print("4. If accuracy is ~100%, the problem is indeed noisy labels in real data")

if __name__ == "__main__":
    main()