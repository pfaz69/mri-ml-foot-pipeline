"""
Calcaneus Segmentation from Foot MRI Images
============================================

Integrated with NIfTI data loading pipeline for foot MRI analysis.
Segments the calcaneus (heel bone) from T1 or T2 weighted MRI sequences.

Usage:
    python calcaneus_segmentation.py --data_dir Data --output_dir Calcaneus_results
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, binary_erosion, binary_dilation
import warnings
import argparse
warnings.filterwarnings('ignore')

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False
    print("Warning: nibabel not available. Install with: pip install nibabel")

try:
    from skimage import filters, morphology, measure
    from skimage.filters import threshold_otsu, gaussian
    from skimage.morphology import disk, remove_small_objects, remove_small_holes
    from skimage.measure import label, regionprops
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("Warning: scikit-image not available. Install with: pip install scikit-image")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


# =============================================================================
# Data Loading (from your pipeline)
# =============================================================================

class NIfTIDataset:
    """Class to store and manage NIfTI data"""
    def __init__(self):
        self.subject_data = {}
        
    def add_subject(self, subject_id, label, seq_type, data, affine=None):
        if subject_id not in self.subject_data:
            self.subject_data[subject_id] = {
                'label': label, 
                't1': None, 
                't2': None,
                't1_affine': None,
                't2_affine': None
            }
        
        if 't1' in seq_type.lower():
            self.subject_data[subject_id]['t1'] = data
            self.subject_data[subject_id]['t1_affine'] = affine
        elif 't2' in seq_type.lower():
            self.subject_data[subject_id]['t2'] = data
            self.subject_data[subject_id]['t2_affine'] = affine


def load_data_from_directory(base_dir='Data'):
    """Scan and load all NIfTI files"""
    if not NIBABEL_AVAILABLE:
        raise ImportError("nibabel required for NIfTI loading")
    
    dataset = NIfTIDataset()
    seen_subjects = {}
    
    for condition in ['Healthy', 'Osteoporosis']:
        condition_path = os.path.join(base_dir, condition)
        if not os.path.exists(condition_path):
            continue
        
        label = 'H' if condition == 'Healthy' else 'O'
        subject_folders = sorted([d for d in os.listdir(condition_path) 
                                 if os.path.isdir(os.path.join(condition_path, d))])
        
        for subject_folder in subject_folders:
            subject_id = subject_folder
            
            if subject_id in seen_subjects:
                raise ValueError(
                    f"ERROR: Subject '{subject_id}' found in both {seen_subjects[subject_id]} "
                    f"and {condition} folders."
                )
            seen_subjects[subject_id] = condition
            
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            
            if not os.path.exists(dwi_path):
                continue
            
            nii_files = [f for f in os.listdir(dwi_path) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            for nii_file in nii_files:
                file_path = os.path.join(dwi_path, nii_file)
                try:
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    affine = img.affine
                    
                    if 'fse_t1' in nii_file.lower():
                        sequence_type = 't1'
                    elif 'fse_t2' in nii_file.lower():
                        sequence_type = 't2'
                    else:
                        continue
                    
                    dataset.add_subject(subject_id, label, sequence_type, data, affine)
                    
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    
    return dataset


# =============================================================================
# Slice Selection (from your pipeline)
# =============================================================================

def calculate_sharpness(image_2d):
    """Calculate sharpness using variance of Laplacian"""
    laplacian = ndimage.laplace(image_2d)
    return np.var(laplacian)


def calculate_contrast(image_2d):
    """Calculate contrast using standard deviation"""
    return np.std(image_2d)


def calculate_snr(image_2d):
    """Calculate signal-to-noise ratio"""
    mean_val = np.mean(image_2d)
    std_val = np.std(image_2d)
    if std_val > 0:
        return mean_val / std_val
    return 0


def select_best_slice(data_4d, method='middle', timepoint=0):
    """
    Select the best slice from 4D data based on quality metric
    
    Args:
        data_4d: 4D array (z, x, y, t)
        method: 'middle', 'sharpest', 'contrast', 'least_noisy'
        timepoint: Which timepoint to use for quality assessment
    
    Returns:
        slice_index: Index of selected slice
        slice_2d: The selected 2D slice at given timepoint
    """
    num_slices = data_4d.shape[0]
    
    if method == 'middle':
        slice_index = num_slices // 2
    
    elif method == 'sharpest':
        scores = [calculate_sharpness(data_4d[z, :, :, timepoint]) 
                  for z in range(num_slices)]
        slice_index = np.argmax(scores)
    
    elif method == 'contrast':
        scores = [calculate_contrast(data_4d[z, :, :, timepoint]) 
                  for z in range(num_slices)]
        slice_index = np.argmax(scores)
    
    elif method == 'least_noisy':
        scores = [calculate_snr(data_4d[z, :, :, timepoint]) 
                  for z in range(num_slices)]
        slice_index = np.argmax(scores)
    
    else:
        raise ValueError(f"Unknown slice selection method: {method}")
    
    slice_2d = data_4d[slice_index, :, :, timepoint]
    return slice_index, slice_2d


# =============================================================================
# Calcaneus Segmentation
# =============================================================================

class CalcaneusSegmenter:
    """
    Segment calcaneus from foot MRI images.
    
    The calcaneus (heel bone) typically appears as the largest, most posterior
    bone structure in sagittal foot MRI views.
    """
    
    def __init__(self,
                 min_bone_size: int = 500,
                 smoothing_sigma: float = 1.5,
                 threshold_percentile: float = None,
                 morphology_radius: int = 3,
                 position_weight: float = 0.5):
        """
        Parameters
        ----------
        min_bone_size : int
            Minimum area (pixels) for valid bone regions
        smoothing_sigma : float
            Gaussian smoothing parameter
        threshold_percentile : float, optional
            Use percentile-based threshold instead of Otsu (e.g., 75)
        morphology_radius : int
            Radius for morphological operations
        position_weight : float
            Weight for posterior position in calcaneus selection (0-1)
            Higher values favor more posterior (lower in image) regions
        """
        self.min_bone_size = min_bone_size
        self.smoothing_sigma = smoothing_sigma
        self.threshold_percentile = threshold_percentile
        self.morphology_radius = morphology_radius
        self.position_weight = position_weight
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-1 range"""
        img_min, img_max = image.min(), image.max()
        if img_max - img_min > 0:
            return (image - img_min) / (img_max - img_min)
        return image.astype(np.float32)
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing: normalization and smoothing"""
        img = self.normalize(image)
        if SKIMAGE_AVAILABLE:
            img = gaussian(img, sigma=self.smoothing_sigma)
        else:
            img = ndimage.gaussian_filter(img, sigma=self.smoothing_sigma)
        return img
    
    def segment(self, 
                image: np.ndarray,
                return_all_bones: bool = False) -> dict:
        """
        Segment calcaneus from 2D MRI slice.
        
        Parameters
        ----------
        image : np.ndarray
            Input 2D MRI image
        return_all_bones : bool
            If True, also return mask of all detected bones
            
        Returns
        -------
        dict with keys:
            'calcaneus_mask': Binary mask of calcaneus
            'calcaneus_area': Area in pixels
            'calcaneus_centroid': (row, col) centroid
            'threshold': Threshold value used
            'num_bones_detected': Number of bone regions found
            'all_bones_mask': (optional) Mask of all bones
            'all_regions': List of all region properties
        """
        if not SKIMAGE_AVAILABLE:
            raise ImportError("scikit-image required for segmentation")
        
        # Preprocess
        img = self.preprocess(image)
        
        # Threshold
        if self.threshold_percentile is not None:
            thresh = np.percentile(img[img > 0], self.threshold_percentile)
        else:
            thresh = threshold_otsu(img)
        
        binary = img > thresh
        
        # Morphological cleanup
        binary = binary_fill_holes(binary)
        binary = remove_small_objects(binary, min_size=self.min_bone_size)
        
        selem = disk(self.morphology_radius)
        binary = morphology.closing(binary, selem)
        binary = morphology.opening(binary, selem)
        
        # Label connected components
        labeled = label(binary)
        regions = regionprops(labeled, intensity_image=image)
        
        # Select calcaneus based on size and position
        calcaneus_mask = np.zeros_like(binary, dtype=np.uint8)
        calcaneus_region = None
        
        if regions:
            # Score each region: combine area and posterior position
            # Calcaneus is large AND posterior (high row index in image coords)
            img_height = image.shape[0]
            
            def calcaneus_score(region):
                # Normalize area (relative to largest)
                max_area = max(r.area for r in regions)
                area_score = region.area / max_area
                
                # Position score: higher row = more posterior
                position_score = region.centroid[0] / img_height
                
                # Combined score
                return (1 - self.position_weight) * area_score + self.position_weight * position_score
            
            calcaneus_region = max(regions, key=calcaneus_score)
            calcaneus_mask = (labeled == calcaneus_region.label).astype(np.uint8)
        
        # Build result
        result = {
            'calcaneus_mask': calcaneus_mask,
            'calcaneus_area': int(calcaneus_mask.sum()) if calcaneus_mask is not None else 0,
            'calcaneus_centroid': calcaneus_region.centroid if calcaneus_region else None,
            'threshold': float(thresh),
            'num_bones_detected': len(regions),
            'all_regions': regions
        }
        
        if return_all_bones:
            result['all_bones_mask'] = binary.astype(np.uint8)
            result['labeled_bones'] = labeled
        
        return result


# =============================================================================
# Visualization
# =============================================================================

def visualize_segmentation(image: np.ndarray,
                          result: dict,
                          subject_id: str = '',
                          label: str = '',
                          slice_info: str = '',
                          save_path: str = None,
                          show_all_bones: bool = True):
    """
    Visualize calcaneus segmentation result.
    
    Parameters
    ----------
    image : np.ndarray
        Original MRI image
    result : dict
        Segmentation result from CalcaneusSegmenter.segment()
    subject_id : str
        Subject identifier for title
    label : str
        'H' or 'O' for Healthy/Osteoporosis
    slice_info : str
        Slice selection info for title
    save_path : str, optional
        Path to save figure
    show_all_bones : bool
        Show outlines of other detected bones
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    calcaneus_mask = result['calcaneus_mask']
    
    # Panel 1: Original image
    axes[0].imshow(image, cmap='gray', origin='lower')
    axes[0].set_title('Original MRI', fontsize=12)
    axes[0].axis('off')
    
    # Panel 2: All bones (if available)
    if 'all_bones_mask' in result and result['all_bones_mask'] is not None:
        axes[1].imshow(result['labeled_bones'], cmap='nipy_spectral', origin='lower')
        axes[1].set_title(f"All Bones ({result['num_bones_detected']} regions)", fontsize=12)
    else:
        axes[1].imshow(calcaneus_mask, cmap='Blues', origin='lower')
        axes[1].set_title('Calcaneus Mask', fontsize=12)
    axes[1].axis('off')
    
    # Panel 3: Overlay
    axes[2].imshow(image, cmap='gray', origin='lower')
    
    # Calcaneus contour (red, filled)
    contours = measure.find_contours(calcaneus_mask.astype(float), 0.5)
    for contour in contours:
        axes[2].fill(contour[:, 1], contour[:, 0], alpha=0.3, color='red')
        axes[2].plot(contour[:, 1], contour[:, 0], 'r-', linewidth=2.5)
    
    # Other bones contours (cyan, dashed) if available
    if show_all_bones and 'labeled_bones' in result:
        labeled = result['labeled_bones']
        calcaneus_label = labeled[calcaneus_mask > 0]
        if len(calcaneus_label) > 0:
            calcaneus_label = calcaneus_label[0]
            for region in result['all_regions']:
                if region.label != calcaneus_label:
                    other_mask = (labeled == region.label)
                    other_contours = measure.find_contours(other_mask.astype(float), 0.5)
                    for c in other_contours:
                        axes[2].plot(c[:, 1], c[:, 0], 'c--', linewidth=1.5, alpha=0.7)
    
    # Add area text
    area = result['calcaneus_area']
    axes[2].text(10, 30, f'Area: {area:,} px', fontsize=11, color='yellow',
                 fontweight='bold', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    axes[2].set_title('Calcaneus Highlighted', fontsize=12)
    axes[2].axis('off')
    
    # Overall title
    condition = 'Healthy' if label == 'H' else 'Osteoporosis' if label == 'O' else label
    title = f'{subject_id} - {condition}'
    if slice_info:
        title += f' - {slice_info}'
    plt.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


# =============================================================================
# Batch Processing
# =============================================================================

def process_all_subjects(dataset: NIfTIDataset,
                        sequence: str = 't1',
                        slice_method: str = 'sharpest',
                        timepoint: int = 0,
                        output_dir: str = 'Calcaneus_results',
                        segmenter_params: dict = None) -> dict:
    """
    Process all subjects in dataset and compute calcaneus areas.
    
    Parameters
    ----------
    dataset : NIfTIDataset
        Loaded dataset
    sequence : str
        't1' or 't2' - which sequence to use
    slice_method : str
        Slice selection method: 'middle', 'sharpest', 'contrast', 'least_noisy'
    timepoint : int
        Which timepoint to use from 4D data
    output_dir : str
        Directory for output images and CSV
    segmenter_params : dict, optional
        Parameters for CalcaneusSegmenter
        
    Returns
    -------
    dict : Results for each subject
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize segmenter
    params = segmenter_params or {}
    segmenter = CalcaneusSegmenter(**params)
    
    results = {}
    
    print("=" * 70)
    print(f"CALCANEUS SEGMENTATION - {sequence.upper()} sequence")
    print("=" * 70)
    print(f"Slice selection: {slice_method}")
    print(f"Timepoint: {timepoint}")
    print(f"Output directory: {output_dir}")
    print()
    
    for subject_id, data in dataset.subject_data.items():
        seq_data = data[sequence]
        
        if seq_data is None:
            print(f"Skipping {subject_id}: No {sequence.upper()} data")
            continue
        
        print(f"Processing {subject_id} ({data['label']})...")
        
        # Handle different data shapes
        if seq_data.ndim == 4:
            num_slices = seq_data.shape[0]
            if num_slices == 1:
                slice_index = 0
                slice_2d = seq_data[0, :, :, timepoint]
                slice_info = f"Slice 0 (only slice), t={timepoint}"
            else:
                slice_index, slice_2d = select_best_slice(seq_data, method=slice_method, timepoint=timepoint)
                slice_info = f"Slice {slice_index}/{num_slices} ({slice_method}), t={timepoint}"
        elif seq_data.ndim == 3:
            # Assume (x, y, t) - single slice with multiple timepoints
            slice_index = 0
            slice_2d = seq_data[:, :, timepoint]
            slice_info = f"Single slice, t={timepoint}"
        else:
            # 2D data
            slice_index = 0
            slice_2d = seq_data
            slice_info = "2D image"
        
        # Segment
        seg_result = segmenter.segment(slice_2d, return_all_bones=True)
        
        # Store results
        results[subject_id] = {
            'label': data['label'],
            'sequence': sequence,
            'slice_index': slice_index,
            'slice_method': slice_method,
            'timepoint': timepoint,
            'calcaneus_area': seg_result['calcaneus_area'],
            'num_bones': seg_result['num_bones_detected'],
            'threshold': seg_result['threshold']
        }
        
        print(f"  → Calcaneus area: {seg_result['calcaneus_area']:,} pixels")
        print(f"  → Bones detected: {seg_result['num_bones_detected']}")
        
        # Save visualization
        save_path = os.path.join(output_dir, 
                                f"{data['label']}_{subject_id}_{sequence}_slice{slice_index}.png")
        visualize_segmentation(slice_2d, seg_result, 
                              subject_id=subject_id,
                              label=data['label'],
                              slice_info=slice_info,
                              save_path=save_path)
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    healthy_areas = [r['calcaneus_area'] for r in results.values() if r['label'] == 'H']
    osteo_areas = [r['calcaneus_area'] for r in results.values() if r['label'] == 'O']
    
    print(f"\nHealthy (n={len(healthy_areas)}):")
    if healthy_areas:
        print(f"  Mean area: {np.mean(healthy_areas):,.0f} ± {np.std(healthy_areas):,.0f} pixels")
        print(f"  Range: {np.min(healthy_areas):,} - {np.max(healthy_areas):,}")
    
    print(f"\nOsteoporosis (n={len(osteo_areas)}):")
    if osteo_areas:
        print(f"  Mean area: {np.mean(osteo_areas):,.0f} ± {np.std(osteo_areas):,.0f} pixels")
        print(f"  Range: {np.min(osteo_areas):,} - {np.max(osteo_areas):,}")
    
    # Save CSV
    if PANDAS_AVAILABLE:
        df = pd.DataFrame([
            {
                'Subject': sid,
                'Label': r['label'],
                'Condition': 'Healthy' if r['label'] == 'H' else 'Osteoporosis',
                'Sequence': r['sequence'].upper(),
                'Slice': r['slice_index'],
                'Timepoint': r['timepoint'],
                'Calcaneus_Area_px': r['calcaneus_area'],
                'Num_Bones_Detected': r['num_bones'],
                'Threshold': r['threshold']
            }
            for sid, r in results.items()
        ])
        
        csv_path = os.path.join(output_dir, 'calcaneus_areas.csv')
        df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")
        
        # Also save summary
        summary_path = os.path.join(output_dir, 'calcaneus_summary.csv')
        summary_df = df.groupby('Condition')['Calcaneus_Area_px'].agg(['count', 'mean', 'std', 'min', 'max'])
        summary_df.to_csv(summary_path)
        print(f"Summary saved to: {summary_path}")
    
    # Create comparison plot
    create_comparison_plot(results, output_dir)
    
    return results


def create_comparison_plot(results: dict, output_dir: str):
    """Create scatter plot comparing calcaneus areas by condition"""
    
    healthy_areas = [r['calcaneus_area'] for sid, r in results.items() if r['label'] == 'H']
    osteo_areas = [r['calcaneus_area'] for sid, r in results.items() if r['label'] == 'O']
    
    healthy_ids = [sid for sid, r in results.items() if r['label'] == 'H']
    osteo_ids = [sid for sid, r in results.items() if r['label'] == 'O']
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Jittered x positions
    np.random.seed(42)
    h_x = np.random.normal(0, 0.08, len(healthy_areas))
    o_x = np.random.normal(1, 0.08, len(osteo_areas))
    
    # Plot points
    ax.scatter(h_x, healthy_areas, c='#00AA00', s=150, marker='o',
               edgecolors='black', linewidths=2, label=f'Healthy (n={len(healthy_areas)})',
               zorder=3)
    ax.scatter(o_x, osteo_areas, c='#DD0000', s=150, marker='s',
               edgecolors='black', linewidths=2, label=f'Osteoporosis (n={len(osteo_areas)})',
               zorder=3)
    
    # Mean lines
    if healthy_areas:
        ax.hlines(np.mean(healthy_areas), -0.3, 0.3, colors='green', 
                  linewidth=3, linestyle='--', alpha=0.7)
    if osteo_areas:
        ax.hlines(np.mean(osteo_areas), 0.7, 1.3, colors='red',
                  linewidth=3, linestyle='--', alpha=0.7)
    
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Healthy', 'Osteoporosis'], fontsize=14, fontweight='bold')
    ax.set_ylabel('Calcaneus Area (pixels)', fontsize=13)
    ax.set_title('Calcaneus Area by Diagnosis', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Stats annotation
    stats_text = ''
    if healthy_areas:
        stats_text += f'Healthy: {np.mean(healthy_areas):,.0f} ± {np.std(healthy_areas):,.0f}\n'
    if osteo_areas:
        stats_text += f'Osteo: {np.mean(osteo_areas):,.0f} ± {np.std(osteo_areas):,.0f}'
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'calcaneus_area_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {save_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Calcaneus Segmentation from Foot MRI')
    parser.add_argument('--data_dir', type=str, default='Data',
                        help='Base directory containing Healthy/Osteoporosis folders')
    parser.add_argument('--output_dir', type=str, default='Calcaneus_results',
                        help='Output directory for results')
    parser.add_argument('--sequence', type=str, default='t1', choices=['t1', 't2'],
                        help='MRI sequence to use (t1 or t2)')
    parser.add_argument('--slice_method', type=str, default='sharpest',
                        choices=['middle', 'sharpest', 'contrast', 'least_noisy'],
                        help='Slice selection method')
    parser.add_argument('--timepoint', type=int, default=0,
                        help='Timepoint index to use from 4D data')
    parser.add_argument('--min_bone_size', type=int, default=500,
                        help='Minimum bone region size in pixels')
    parser.add_argument('--smoothing', type=float, default=1.5,
                        help='Gaussian smoothing sigma')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("CALCANEUS SEGMENTATION PIPELINE")
    print("=" * 70)
    
    # Load dataset
    print(f"\nLoading data from: {args.data_dir}")
    dataset = load_data_from_directory(args.data_dir)
    
    complete = sum(1 for d in dataset.subject_data.values() 
                   if d['t1'] is not None and d['t2'] is not None)
    print(f"Loaded {len(dataset.subject_data)} subjects ({complete} with both T1 and T2)")
    
    # Process
    segmenter_params = {
        'min_bone_size': args.min_bone_size,
        'smoothing_sigma': args.smoothing,
        'position_weight': 0.5
    }
    
    results = process_all_subjects(
        dataset,
        sequence=args.sequence,
        slice_method=args.slice_method,
        timepoint=args.timepoint,
        output_dir=args.output_dir,
        segmenter_params=segmenter_params
    )
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"Check '{args.output_dir}/' for results")


if __name__ == "__main__":
    main()