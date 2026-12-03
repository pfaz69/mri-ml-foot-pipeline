"""
Interactive ROI Segmentation Tool for Foot MRI
==============================================

Copyright (c) 2025 Paolo Fazzini
All rights reserved.

Interactive GUI to segment regions of interest from 4D NIfTI MRI data.

Features:
- Auto-scans Data/Healthy and Data/Osteoporosis directories
- Processes all subjects (XXX format) sequentially
- Slice selection with sharpest slice indicator
- Click to place seed points for region growing
- Brush tools for adding/subtracting from mask
- Preview with smoothed boundaries before saving
- Applies mask to all slices and timepoints
- Saves masked volume to mirrored directory structure (Data_s/)

Usage:
    python interactive_roi_segmentation.py
    python interactive_roi_segmentation.py --data_dir /path/to/Data

Requirements:
    pip install nibabel matplotlib scikit-image numpy scipy
"""

import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, label as ndimage_label
from scipy.interpolate import splprep, splev
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# Version and copyright info
__version__ = "1.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2025 Paolo Fazzini"
__license__ = "All rights reserved"

try:
    import nibabel as nib
except ImportError:
    raise ImportError("nibabel required. Install with: pip install nibabel")

try:
    from skimage.filters import gaussian
    from skimage.morphology import remove_small_holes, remove_small_objects
    from skimage.measure import find_contours
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("Note: scikit-image not available, using scipy for smoothing")


# =============================================================================
# Mask Post-Processing (Smoothing & Cleanup)
# =============================================================================

class MaskProcessor:
    """
    Process raw segmentation masks into clean, simply-connected regions
    with smooth curved boundaries.
    """
    
    def __init__(self, 
                 min_region_size: int = 100,
                 max_hole_size: int = 500,
                 smoothing_factor: float = 0.02,
                 spline_points: int = 200):
        """
        Parameters
        ----------
        min_region_size : int
            Minimum size (pixels) for a region to be kept
        max_hole_size : int
            Maximum size of holes to fill within regions
        smoothing_factor : float
            Spline smoothing factor (0 = interpolating, higher = smoother)
            0.02 gives moderate smoothing
        spline_points : int
            Number of points to sample along smoothed contour
        """
        self.min_region_size = min_region_size
        self.max_hole_size = max_hole_size
        self.smoothing_factor = smoothing_factor
        self.spline_points = spline_points
    
    def process(self, mask: np.ndarray) -> tuple:
        """
        Process raw mask into clean regions with smooth boundaries.
        
        Parameters
        ----------
        mask : np.ndarray
            Binary mask (bool or 0/1)
            
        Returns
        -------
        cleaned_mask : np.ndarray
            Cleaned binary mask with smooth boundaries
        contours : list
            List of smoothed contour arrays for each region
        num_regions : int
            Number of separate regions found
        """
        if mask is None or not mask.any():
            return np.zeros_like(mask, dtype=bool), [], 0
        
        mask = mask.astype(bool)
        
        # Step 1: Remove small isolated regions (noise)
        if SKIMAGE_AVAILABLE:
            cleaned = remove_small_objects(mask, min_size=self.min_region_size)
        else:
            cleaned = self._remove_small_objects_scipy(mask, self.min_region_size)
        
        # Step 2: Label connected components
        labeled, num_regions = ndimage_label(cleaned)
        
        if num_regions == 0:
            return np.zeros_like(mask, dtype=bool), [], 0
        
        # Step 3: Process each region separately
        final_mask = np.zeros_like(mask, dtype=bool)
        all_contours = []
        
        for region_id in range(1, num_regions + 1):
            region_mask = (labeled == region_id)
            
            # Fill holes in this region
            if SKIMAGE_AVAILABLE:
                region_mask = remove_small_holes(region_mask, area_threshold=self.max_hole_size)
            else:
                region_mask = binary_fill_holes(region_mask)
            
            # Get contour and smooth it
            smoothed_contour = self._smooth_region_contour(region_mask)
            
            if smoothed_contour is not None and len(smoothed_contour) > 3:
                # Create mask from smoothed contour
                smooth_mask = self._contour_to_mask(smoothed_contour, mask.shape)
                final_mask |= smooth_mask
                all_contours.append(smoothed_contour)
            else:
                # Keep original if smoothing failed
                final_mask |= region_mask
        
        return final_mask, all_contours, len(all_contours)
    
    def _smooth_region_contour(self, region_mask: np.ndarray) -> np.ndarray:
        """
        Extract contour from region and smooth it using splines.
        
        Returns
        -------
        np.ndarray : Smoothed contour points (N, 2) or None if failed
        """
        # Find contours
        if SKIMAGE_AVAILABLE:
            contours = find_contours(region_mask.astype(float), 0.5)
        else:
            contours = self._find_contours_scipy(region_mask)
        
        if not contours:
            return None
        
        # Use the longest contour (main boundary)
        contour = max(contours, key=len)
        
        if len(contour) < 10:
            return contour  # Too few points to smooth
        
        # Smooth using B-spline
        try:
            # Close the contour if not already closed
            if not np.allclose(contour[0], contour[-1]):
                contour = np.vstack([contour, contour[0]])
            
            # Parametric spline fitting
            # Reduce points first if contour is very long (for speed)
            if len(contour) > 500:
                indices = np.linspace(0, len(contour)-1, 500, dtype=int)
                contour = contour[indices]
            
            # Fit spline
            tck, u = splprep([contour[:, 0], contour[:, 1]], 
                           s=len(contour) * self.smoothing_factor,
                           per=True)  # Periodic (closed) spline
            
            # Evaluate spline at more points for smooth curve
            u_new = np.linspace(0, 1, self.spline_points)
            smooth_y, smooth_x = splev(u_new, tck)
            
            smoothed = np.column_stack([smooth_y, smooth_x])
            return smoothed
            
        except Exception as e:
            # If spline fitting fails, return original contour
            return contour
    
    def _contour_to_mask(self, contour: np.ndarray, shape: tuple) -> np.ndarray:
        """Convert a contour to a filled binary mask."""
        from matplotlib.path import Path
        
        # Create a path from the contour
        # Contour is in (row, col) format, Path expects (x, y) = (col, row)
        path = Path(contour[:, ::-1])  # Swap to (col, row)
        
        # Create coordinate grid
        y, x = np.mgrid[:shape[0], :shape[1]]
        points = np.column_stack([x.ravel(), y.ravel()])
        
        # Check which points are inside the path
        mask = path.contains_points(points).reshape(shape)
        
        return mask
    
    def _remove_small_objects_scipy(self, mask: np.ndarray, min_size: int) -> np.ndarray:
        """Remove small objects using scipy (fallback if skimage unavailable)."""
        labeled, num_features = ndimage_label(mask)
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        
        # Create mask of regions to keep
        keep = np.zeros(num_features + 1, dtype=bool)
        keep[0] = False  # Background
        for i, size in enumerate(sizes, 1):
            keep[i] = size >= min_size
        
        return keep[labeled]
    
    def _find_contours_scipy(self, mask: np.ndarray) -> list:
        """Find contours using scipy (fallback if skimage unavailable)."""
        # Simple edge detection
        from scipy.ndimage import binary_erosion
        
        edges = mask & ~binary_erosion(mask)
        
        # Find edge coordinates
        coords = np.array(np.where(edges)).T
        
        if len(coords) == 0:
            return []
        
        # Simple ordering (not perfect but works for convex-ish shapes)
        # For proper contour tracing, skimage is much better
        return [coords]


# =============================================================================
# File Scanner
# =============================================================================

class FileScanner:
    """
    Scans Data directory for NIfTI files following the structure:
    Data/{Condition}/{XXX}/dwi/fse_t1.nii and fse_t2.nii
    
    Returns files in order: all Healthy first, then all Osteoporosis
    Within each condition: by subject number, T1 before T2
    """
    
    def __init__(self, data_dir: str = 'Data'):
        self.data_dir = data_dir
        self.file_list = []  # List of (filepath, condition, subject_id, sequence)
        
    def scan(self) -> list:
        """
        Scan directory and return ordered list of files to process.
        
        Returns
        -------
        list of tuples: (filepath, condition, subject_id, sequence)
        """
        self.file_list = []
        
        # Process Healthy first, then Osteoporosis
        for condition in ['Healthy', 'Osteoporosis']:
            condition_path = os.path.join(self.data_dir, condition)
            
            if not os.path.exists(condition_path):
                print(f"Warning: {condition_path} not found, skipping")
                continue
            
            # Find all subject folders (3-digit pattern)
            subject_folders = []
            for item in os.listdir(condition_path):
                item_path = os.path.join(condition_path, item)
                if os.path.isdir(item_path) and re.match(r'^\d{3}$', item):
                    subject_folders.append(item)
            
            # Sort numerically
            subject_folders.sort(key=lambda x: int(x))
            
            # For each subject, look for T1 and T2 files
            for subject_id in subject_folders:
                dwi_path = os.path.join(condition_path, subject_id, 'dwi')
                
                if not os.path.exists(dwi_path):
                    print(f"Warning: {dwi_path} not found, skipping subject {subject_id}")
                    continue
                
                # Look for T1 and T2 files (handle both .nii and .nii.gz)
                for sequence in ['t1', 't2']:
                    # Try different possible filenames
                    possible_files = [
                        os.path.join(dwi_path, f'fse_{sequence}.nii'),
                        os.path.join(dwi_path, f'fse_{sequence}.nii.gz'),
                        os.path.join(dwi_path, f'FSE_{sequence.upper()}.nii'),
                        os.path.join(dwi_path, f'FSE_{sequence.upper()}.nii.gz'),
                    ]
                    
                    found_file = None
                    for filepath in possible_files:
                        if os.path.exists(filepath):
                            found_file = filepath
                            break
                    
                    # Also search for any file containing fse_t1 or fse_t2
                    if found_file is None:
                        pattern = os.path.join(dwi_path, f'*fse_{sequence}*')
                        matches = glob.glob(pattern, recursive=False)
                        if matches:
                            found_file = matches[0]
                    
                    if found_file:
                        self.file_list.append((
                            found_file,
                            condition,
                            subject_id,
                            sequence.upper()
                        ))
                    else:
                        print(f"Warning: No {sequence.upper()} file found for {condition}/{subject_id}")
        
        return self.file_list
    
    def get_file_count(self) -> int:
        """Return total number of files to process."""
        return len(self.file_list)
    
    def get_file_info(self, index: int) -> tuple:
        """Get file info at given index."""
        if 0 <= index < len(self.file_list):
            return self.file_list[index]
        return None
    
    def print_summary(self):
        """Print summary of found files."""
        print("\n" + "=" * 60)
        print("FILES TO PROCESS")
        print("=" * 60)
        
        healthy_count = sum(1 for f in self.file_list if f[1] == 'Healthy')
        osteo_count = sum(1 for f in self.file_list if f[1] == 'Osteoporosis')
        
        print(f"Total files: {len(self.file_list)}")
        print(f"  Healthy: {healthy_count}")
        print(f"  Osteoporosis: {osteo_count}")
        print()
        
        for i, (filepath, condition, subject_id, sequence) in enumerate(self.file_list):
            print(f"  {i+1:3d}. [{condition[:1]}] {subject_id} - {sequence}: {os.path.basename(filepath)}")
        
        print("=" * 60 + "\n")


class RegionGrower:
    """Region growing segmentation from seed points."""
    
    def __init__(self, image: np.ndarray, tolerance: float = 0.1):
        """
        Parameters
        ----------
        image : np.ndarray
            2D image (normalized to 0-1)
        tolerance : float
            Intensity tolerance for region growing (0-1 scale)
        """
        self.image = image
        self.tolerance = tolerance
        self.height, self.width = image.shape
    
    def grow_from_seed(self, seed_y: int, seed_x: int) -> np.ndarray:
        """
        Grow region from a single seed point.
        
        Parameters
        ----------
        seed_y, seed_x : int
            Seed point coordinates
            
        Returns
        -------
        np.ndarray : Binary mask of grown region
        """
        mask = np.zeros((self.height, self.width), dtype=bool)
        
        # Check bounds
        if not (0 <= seed_y < self.height and 0 <= seed_x < self.width):
            return mask
        
        seed_intensity = self.image[seed_y, seed_x]
        
        # BFS region growing
        visited = np.zeros((self.height, self.width), dtype=bool)
        queue = deque([(seed_y, seed_x)])
        visited[seed_y, seed_x] = True
        
        while queue:
            y, x = queue.popleft()
            
            # Check intensity similarity
            if abs(self.image[y, x] - seed_intensity) <= self.tolerance:
                mask[y, x] = True
                
                # Add 4-connected neighbors
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < self.height and 0 <= nx < self.width 
                        and not visited[ny, nx]):
                        visited[ny, nx] = True
                        queue.append((ny, nx))
        
        # Fill holes in the mask
        mask = binary_fill_holes(mask)
        
        return mask


class InteractiveROISegmenter:
    """
    Interactive GUI for ROI segmentation of 4D NIfTI data.
    Auto-scans Data directory and processes files sequentially.
    """
    
    def __init__(self, data_dir: str = 'Data'):
        self.data_dir = data_dir
        self.scanner = FileScanner(data_dir)
        
        # File management
        self.file_list = []
        self.current_file_index = 0
        
        # Current file data
        self.nifti_img = None
        self.data_4d = None
        self.affine = None
        self.header = None
        self.input_path = None
        self.current_condition = None
        self.current_subject = None
        self.current_sequence = None
        
        self.sharpest_slice_idx = 0
        self.current_slice_idx = 0  # Currently displayed slice (user can change)
        self.num_slices = 1  # Total number of slices
        self.display_image = None  # 2D image being displayed
        self.normalized_image = None  # Normalized version for region growing
        
        # ROI state
        self.seed_points = []  # List of (y, x) seed points
        self.roi_masks = []  # List of individual ROI masks
        self.combined_mask = None  # Union of all ROI masks
        
        # Processed mask (after smoothing)
        self.processed_mask = None
        self.processed_contours = []
        self.mask_processor = MaskProcessor(
            min_region_size=100,
            max_hole_size=500,
            smoothing_factor=0.02,  # Moderate smoothing
            spline_points=200
        )
        
        # Preview mode
        self.preview_mode = False
        
        # Tool mode: 'seed' for region growing, 'brush_add' for painting, 'brush_sub' for erasing
        self.tool_mode = 'seed'
        self.brush_radius = 15  # Brush radius in pixels
        self.brush_active = False  # True while mouse is held down for brushing
        self.last_brush_pos = None  # For continuous brushing while dragging
        
        # GUI elements
        self.fig = None
        self.ax_image = None
        self.ax_slider = None
        self.ax_brush_slider = None
        self.ax_slice_slider = None
        self.ax_buttons = {}
        self.slider = None
        self.brush_slider = None
        self.slice_slider = None
        self.img_display = None
        self.mask_overlay = None
        self.seed_markers = []
        self.contour_artists = []  # For drawing smooth contours in preview
        self.brush_cursor = None  # Circle showing brush size
        self.info_text = None
        self.preview_text = None
        self.tool_indicator = None  # Shows current tool mode
        
        # Zoom state
        self.zoom_base_xlim = None
        self.zoom_base_ylim = None
        self.zoom_factor = 1.0
        
        # Settings
        self.tolerance = 0.1  # Initial tolerance
        self.overlay_alpha = 0.4
        self.overlay_color = [1, 0, 0]  # Red
        self.preview_color = [0, 1, 0]  # Green for preview
    
    def calculate_sharpness(self, image_2d: np.ndarray) -> float:
        """Calculate sharpness using variance of Laplacian."""
        laplacian = ndimage.laplace(image_2d)
        return np.var(laplacian)
    
    def find_sharpest_slice(self, data_4d: np.ndarray, timepoint: int = 0) -> int:
        """Find the sharpest slice in the z-dimension."""
        num_slices = data_4d.shape[0]
        
        if num_slices == 1:
            return 0
        
        sharpness_scores = []
        for z in range(num_slices):
            score = self.calculate_sharpness(data_4d[z, :, :, timepoint])
            sharpness_scores.append(score)
        
        return int(np.argmax(sharpness_scores))
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-1 range."""
        img_min, img_max = image.min(), image.max()
        if img_max - img_min > 0:
            return (image - img_min) / (img_max - img_min)
        return np.zeros_like(image, dtype=np.float32)
    
    def load_nifti(self, filepath: str, condition: str = None, 
                   subject_id: str = None, sequence: str = None):
        """Load NIfTI file and prepare for visualization."""
        print(f"Loading: {filepath}")
        
        self.input_path = filepath
        self.current_condition = condition
        self.current_subject = subject_id
        self.current_sequence = sequence
        
        self.nifti_img = nib.load(filepath)
        self.data_4d = self.nifti_img.get_fdata()
        self.affine = self.nifti_img.affine
        self.header = self.nifti_img.header
        
        print(f"  Data shape: {self.data_4d.shape}")
        
        # Handle different dimensionalities
        if self.data_4d.ndim == 3:
            # Add time dimension
            self.data_4d = self.data_4d[:, :, :, np.newaxis]
            print(f"  Expanded to 4D: {self.data_4d.shape}")
        
        # Store number of slices
        self.num_slices = self.data_4d.shape[0]
        
        # Find sharpest slice
        self.sharpest_slice_idx = self.find_sharpest_slice(self.data_4d, timepoint=0)
        self.current_slice_idx = self.sharpest_slice_idx  # Start at sharpest
        print(f"  Sharpest slice: {self.sharpest_slice_idx} of {self.num_slices}")
        
        # Get display image (current slice, first timepoint)
        self.display_image = self.data_4d[self.current_slice_idx, :, :, 0].copy()
        self.normalized_image = self.normalize_image(self.display_image)
        
        # Reset ROI state
        self.seed_points = []
        self.roi_masks = []
        self.combined_mask = np.zeros(self.display_image.shape, dtype=bool)
    
    def update_combined_mask(self):
        """Recompute combined mask from all individual ROI masks."""
        self.combined_mask = np.zeros(self.display_image.shape, dtype=bool)
        for mask in self.roi_masks:
            self.combined_mask |= mask
    
    def grow_region_at_seed(self, seed_y: int, seed_x: int) -> np.ndarray:
        """Grow region from seed point with current tolerance."""
        grower = RegionGrower(self.normalized_image, self.tolerance)
        return grower.grow_from_seed(seed_y, seed_x)
    
    def regrow_all_regions(self):
        """Regrow all regions with current tolerance setting."""
        self.roi_masks = []
        for (seed_y, seed_x) in self.seed_points:
            mask = self.grow_region_at_seed(seed_y, seed_x)
            self.roi_masks.append(mask)
        self.update_combined_mask()
    
    def create_overlay_image(self) -> np.ndarray:
        """Create RGB image with mask overlay."""
        # Normalize display image for visualization
        display_norm = self.normalize_image(self.display_image)
        
        # Create RGB image
        rgb = np.stack([display_norm, display_norm, display_norm], axis=-1)
        
        # Apply overlay where mask is True
        if self.combined_mask is not None and self.combined_mask.any():
            for c in range(3):
                rgb[:, :, c] = np.where(
                    self.combined_mask,
                    (1 - self.overlay_alpha) * rgb[:, :, c] + self.overlay_alpha * self.overlay_color[c],
                    rgb[:, :, c]
                )
        
        return rgb
    
    def update_display(self):
        """Update the displayed image with current mask overlay."""
        overlay = self.create_overlay_image()
        self.img_display.set_data(overlay)
        
        # Update seed markers
        for marker in self.seed_markers:
            marker.remove()
        self.seed_markers = []
        
        for i, (seed_y, seed_x) in enumerate(self.seed_points):
            marker = Circle((seed_x, seed_y), radius=5, fill=False, 
                          edgecolor='yellow', linewidth=2)
            self.ax_image.add_patch(marker)
            self.seed_markers.append(marker)
        
        # Update title with file info and ROI stats
        n_rois = len(self.seed_points)
        area = self.combined_mask.sum() if self.combined_mask is not None else 0
        
        # Build info string
        condition_str = self.current_condition or "Unknown"
        subject_str = self.current_subject or "???"
        sequence_str = self.current_sequence or "?"
        
        # Slice info
        slice_str = f"Slice {self.current_slice_idx}/{self.num_slices-1}"
        if self.current_slice_idx == self.sharpest_slice_idx:
            slice_str += " (sharpest)"
        
        self.ax_image.set_title(
            f'[{condition_str}] Subject {subject_str} - {sequence_str} | {slice_str}\n'
            f'ROIs: {n_rois} | Area: {area:,} px | Tolerance: {self.tolerance:.3f}',
            fontsize=11, fontweight='bold'
        )
        
        # Update progress info text
        if self.info_text is not None:
            progress = f"File {self.current_file_index + 1} of {len(self.file_list)}"
            self.info_text.set_text(progress)
        
        self.fig.canvas.draw_idle()
    
    def on_click(self, event):
        """Handle mouse click to add seed point or start brushing."""
        if event.inaxes != self.ax_image:
            return
        if event.button != 1:  # Left click only
            return
        
        # Ignore clicks in preview mode
        if self.preview_mode:
            return
        
        # Get coordinates (matplotlib gives x, y but image is row, col)
        x, y = int(round(event.xdata)), int(round(event.ydata))
        
        # Check bounds
        if not (0 <= y < self.display_image.shape[0] and 
                0 <= x < self.display_image.shape[1]):
            return
        
        if self.tool_mode in ['brush_add', 'brush_sub']:
            # Start brushing
            self.brush_active = True
            self.last_brush_pos = (y, x)
            self.brush_at_position(y, x)
            self.update_display()
        else:
            # Add seed and grow region
            print(f"  Seed point added at ({y}, {x})")
            self.seed_points.append((y, x))
            mask = self.grow_region_at_seed(y, x)
            self.roi_masks.append(mask)
            self.update_combined_mask()
            self.update_display()
    
    def on_mouse_release(self, event):
        """Handle mouse button release (stop brushing)."""
        if event.button == 1:
            self.brush_active = False
            self.last_brush_pos = None
    
    def on_mouse_move(self, event):
        """Handle mouse movement for brush dragging and cursor display."""
        if event.inaxes != self.ax_image:
            # Hide brush cursor when outside image
            if self.brush_cursor is not None:
                self.brush_cursor.set_visible(False)
                self.fig.canvas.draw_idle()
            return
        
        x, y = event.xdata, event.ydata
        
        # Update brush cursor position if in brush mode
        if self.tool_mode in ['brush_add', 'brush_sub'] and not self.preview_mode:
            if self.brush_cursor is not None:
                self.brush_cursor.set_center((x, y))
                self.brush_cursor.set_visible(True)
                self.fig.canvas.draw_idle()
        
        # If brushing (mouse held down), brush along the path
        if self.brush_active and self.tool_mode in ['brush_add', 'brush_sub']:
            ix, iy = int(round(x)), int(round(y))
            
            # Check bounds
            if not (0 <= iy < self.display_image.shape[0] and 
                    0 <= ix < self.display_image.shape[1]):
                return
            
            # Interpolate between last position and current for smooth brushing
            if self.last_brush_pos is not None:
                self.brush_line(self.last_brush_pos, (iy, ix))
            else:
                self.brush_at_position(iy, ix)
            
            self.last_brush_pos = (iy, ix)
            self.update_display()
    
    def brush_at_position(self, y: int, x: int):
        """Apply brush at the given position (add or subtract based on mode)."""
        if self.combined_mask is None:
            # Initialize mask if needed
            self.combined_mask = np.zeros(self.display_image.shape, dtype=bool)
        
        # Create circular brush mask
        h, w = self.combined_mask.shape
        yy, xx = np.ogrid[:h, :w]
        brush_mask = ((yy - y)**2 + (xx - x)**2) <= self.brush_radius**2
        
        if self.tool_mode == 'brush_add':
            # Add to mask
            self.combined_mask[brush_mask] = True
        else:  # brush_sub
            # Remove from mask
            self.combined_mask[brush_mask] = False
    
    def brush_line(self, pos1: tuple, pos2: tuple):
        """Brush along a line between two positions (for smooth dragging)."""
        y1, x1 = pos1
        y2, x2 = pos2
        
        # Calculate distance
        dist = max(abs(y2 - y1), abs(x2 - x1))
        
        if dist == 0:
            self.brush_at_position(y1, x1)
            return
        
        # Interpolate points along the line
        for i in range(int(dist) + 1):
            t = i / dist
            y = int(round(y1 + t * (y2 - y1)))
            x = int(round(x1 + t * (x2 - x1)))
            self.brush_at_position(y, x)
    
    def cycle_tool_mode(self, event):
        """Cycle through tool modes: seed -> brush_add -> brush_sub -> seed."""
        if self.preview_mode:
            return
        
        if self.tool_mode == 'seed':
            self.tool_mode = 'brush_add'
            self.btn_tool.label.set_text('Brush: Add')
            # Show brush cursor in green
            if self.brush_cursor is None:
                self.brush_cursor = Circle((0, 0), radius=self.brush_radius,
                                          fill=False, edgecolor='lime', 
                                          linewidth=2, linestyle='--')
                self.ax_image.add_patch(self.brush_cursor)
            else:
                self.brush_cursor.set_edgecolor('lime')
            self.brush_cursor.set_visible(True)
            print("  Switched to BRUSH ADD mode - paint to add areas to ROI")
        
        elif self.tool_mode == 'brush_add':
            self.tool_mode = 'brush_sub'
            self.btn_tool.label.set_text('Brush: Subtract')
            # Change cursor color to cyan for subtract
            if self.brush_cursor is not None:
                self.brush_cursor.set_edgecolor('cyan')
            print("  Switched to BRUSH SUBTRACT mode - paint to remove areas from ROI")
        
        else:  # brush_sub
            self.tool_mode = 'seed'
            self.btn_tool.label.set_text('Seed: Grow')
            # Hide brush cursor
            if self.brush_cursor is not None:
                self.brush_cursor.set_visible(False)
            print("  Switched to SEED mode - click to grow regions")
        
        self.update_tool_indicator()
        self.fig.canvas.draw_idle()
    
    def on_brush_size_change(self, val):
        """Handle brush size slider change."""
        self.brush_radius = int(val)
        if self.brush_cursor is not None:
            self.brush_cursor.set_radius(self.brush_radius)
            self.fig.canvas.draw_idle()
        self.update_tool_indicator()
    
    def on_slice_change(self, val):
        """Handle slice slider change - update displayed image."""
        new_slice = int(val)
        if new_slice == self.current_slice_idx:
            return
        
        self.current_slice_idx = new_slice
        
        # Update display image to new slice
        self.display_image = self.data_4d[self.current_slice_idx, :, :, 0].copy()
        self.normalized_image = self.normalize_image(self.display_image)
        
        # Update the image display (keep the same mask overlay)
        self.update_display()
        print(f"  Switched to slice {self.current_slice_idx}" + 
              (" (sharpest)" if self.current_slice_idx == self.sharpest_slice_idx else ""))
    
    def update_tool_indicator(self):
        """Update the tool mode indicator text."""
        if self.tool_indicator is not None:
            if self.tool_mode == 'brush_add':
                self.tool_indicator.set_text(f'BRUSH ADD (size: {self.brush_radius})')
                self.tool_indicator.set_color('lime')
                self.tool_indicator.set_bbox(dict(boxstyle='round', facecolor='black', alpha=0.8))
            elif self.tool_mode == 'brush_sub':
                self.tool_indicator.set_text(f'BRUSH SUBTRACT (size: {self.brush_radius})')
                self.tool_indicator.set_color('cyan')
                self.tool_indicator.set_bbox(dict(boxstyle='round', facecolor='black', alpha=0.8))
            else:
                self.tool_indicator.set_text('SEED GROW')
                self.tool_indicator.set_color('red')
                self.tool_indicator.set_bbox(dict(boxstyle='round', facecolor='white', alpha=0.8))
            self.tool_indicator.set_visible(not self.preview_mode)
    
    def on_scroll(self, event):
        """Handle mouse scroll for zoom."""
        if event.inaxes != self.ax_image:
            return
        
        # Get current axis limits
        cur_xlim = self.ax_image.get_xlim()
        cur_ylim = self.ax_image.get_ylim()
        
        # Get mouse position
        xdata, ydata = event.xdata, event.ydata
        
        # Zoom factor
        if event.button == 'up':
            scale_factor = 0.8  # Zoom in
        elif event.button == 'down':
            scale_factor = 1.25  # Zoom out
        else:
            return
        
        # Calculate new limits centered on mouse position
        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor
        
        # Limit zoom out to original size
        orig_width = self.zoom_base_xlim[1] - self.zoom_base_xlim[0]
        orig_height = self.zoom_base_ylim[1] - self.zoom_base_ylim[0]
        
        if new_width > orig_width or new_height > orig_height:
            # Reset to original view
            self.ax_image.set_xlim(self.zoom_base_xlim)
            self.ax_image.set_ylim(self.zoom_base_ylim)
        else:
            # Calculate relative position of mouse in current view
            relx = (xdata - cur_xlim[0]) / (cur_xlim[1] - cur_xlim[0])
            rely = (ydata - cur_ylim[0]) / (cur_ylim[1] - cur_ylim[0])
            
            # New limits keeping mouse position fixed
            new_xlim = [xdata - new_width * relx, xdata + new_width * (1 - relx)]
            new_ylim = [ydata - new_height * rely, ydata + new_height * (1 - rely)]
            
            # Clamp to image bounds
            if new_xlim[0] < self.zoom_base_xlim[0]:
                new_xlim = [self.zoom_base_xlim[0], self.zoom_base_xlim[0] + new_width]
            if new_xlim[1] > self.zoom_base_xlim[1]:
                new_xlim = [self.zoom_base_xlim[1] - new_width, self.zoom_base_xlim[1]]
            if new_ylim[0] < self.zoom_base_ylim[0]:
                new_ylim = [self.zoom_base_ylim[0], self.zoom_base_ylim[0] + new_height]
            if new_ylim[1] > self.zoom_base_ylim[1]:
                new_ylim = [self.zoom_base_ylim[1] - new_height, self.zoom_base_ylim[1]]
            
            self.ax_image.set_xlim(new_xlim)
            self.ax_image.set_ylim(new_ylim)
        
        self.fig.canvas.draw_idle()
    
    def on_slider_change(self, val):
        """Handle slider release - regrow all regions with new tolerance."""
        self.tolerance = val
        if self.seed_points:
            self.regrow_all_regions()
            self.update_display()
    
    def on_undo(self, event):
        """Remove last seed point and its ROI."""
        if self.seed_points:
            removed = self.seed_points.pop()
            self.roi_masks.pop()
            self.update_combined_mask()
            print(f"  Undone seed at {removed}")
            self.update_display()
    
    def on_clear(self, event):
        """Clear all ROIs."""
        self.seed_points = []
        self.roi_masks = []
        self.combined_mask = np.zeros(self.display_image.shape, dtype=bool)
        print("  Cleared all ROIs")
        self.update_display()
    
    def show_about(self, event):
        """Show About dialog with copyright information."""
        import tkinter as tk
        from tkinter import messagebox
        
        # Create hidden root window
        root = tk.Tk()
        root.withdraw()
        
        about_text = f"""Interactive ROI Segmentation Tool
Version {__version__}

{__copyright__}
{__license__}

A tool for interactive segmentation of regions 
of interest from 4D NIfTI MRI data.

Features:
• Region growing from seed points
• Brush tools for mask editing
• Smooth boundary generation
• Batch processing support"""
        
        messagebox.showinfo("About", about_text)
        root.destroy()
    
    def on_save(self, event):
        """Show preview of cleaned mask before saving."""
        if self.preview_mode:
            # Already in preview mode - this is confirm
            self.confirm_save()
            return
        
        if self.combined_mask is None or not self.combined_mask.any():
            print("  Warning: No ROI defined!")
            return
        
        # Process the mask (smooth, fill holes, separate regions)
        print("  Processing mask (smoothing boundaries)...")
        self.processed_mask, self.processed_contours, num_regions = \
            self.mask_processor.process(self.combined_mask)
        
        print(f"  Found {num_regions} region(s) after processing")
        
        # Enter preview mode
        self.preview_mode = True
        self.show_preview()
    
    def show_preview(self):
        """Display the processed mask preview."""
        # Clear previous contour artists
        for artist in self.contour_artists:
            artist.remove()
        self.contour_artists = []
        
        # Update overlay to show processed mask in green
        overlay = self.create_preview_overlay()
        self.img_display.set_data(overlay)
        
        # Draw smooth contours
        for contour in self.processed_contours:
            # Contour is (row, col), plot needs (col, row)
            line, = self.ax_image.plot(contour[:, 1], contour[:, 0], 
                                       'g-', linewidth=2.5)
            self.contour_artists.append(line)
        
        # Update title to show preview mode
        num_regions = len(self.processed_contours)
        area = self.processed_mask.sum() if self.processed_mask is not None else 0
        
        self.ax_image.set_title(
            f'PREVIEW - {num_regions} region(s) | Area: {area:,} px\n'
            f'Green = smoothed boundaries | Click "Confirm" to save or "Cancel" to edit',
            fontsize=11, fontweight='bold', color='green'
        )
        
        # Show preview indicator
        if self.preview_text is None:
            self.preview_text = self.fig.text(
                0.5, 0.92, '*** PREVIEW MODE ***',
                fontsize=14, fontweight='bold', color='green',
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9)
            )
        else:
            self.preview_text.set_visible(True)
        
        # Update button labels
        self.btn_save.label.set_text('Confirm')
        self.btn_skip.label.set_text('Cancel')
        
        self.fig.canvas.draw_idle()
    
    def create_preview_overlay(self) -> np.ndarray:
        """Create RGB image with processed mask overlay in green."""
        display_norm = self.normalize_image(self.display_image)
        rgb = np.stack([display_norm, display_norm, display_norm], axis=-1)
        
        if self.processed_mask is not None and self.processed_mask.any():
            for c in range(3):
                rgb[:, :, c] = np.where(
                    self.processed_mask,
                    (1 - self.overlay_alpha) * rgb[:, :, c] + self.overlay_alpha * self.preview_color[c],
                    rgb[:, :, c]
                )
        
        return rgb
    
    def confirm_save(self):
        """Confirm and save the processed mask."""
        print("  Saving processed mask...")
        
        # Create output path
        output_path = self.create_output_path(self.input_path)
        
        # Apply PROCESSED mask to entire 4D volume
        masked_data = self.apply_mask_to_volume(use_processed=True)
        
        # Save as NIfTI
        self.save_nifti(masked_data, output_path)
        
        print(f"  Saved to: {output_path}")
        
        # Exit preview mode and load next
        self.exit_preview_mode()
        self.load_next_file()
    
    def cancel_preview(self):
        """Cancel preview and return to editing mode."""
        print("  Preview cancelled, returning to edit mode")
        self.exit_preview_mode()
        self.update_display()
    
    def exit_preview_mode(self):
        """Exit preview mode and reset state."""
        self.preview_mode = False
        self.processed_mask = None
        self.processed_contours = []
        
        # Clear contour artists
        for artist in self.contour_artists:
            artist.remove()
        self.contour_artists = []
        
        # Hide preview text
        if self.preview_text is not None:
            self.preview_text.set_visible(False)
        
        # Reset button labels
        self.btn_save.label.set_text('Save & Next')
        self.btn_skip.label.set_text('Skip')
    
    def on_skip(self, event):
        """Skip current file without saving, or cancel preview."""
        if self.preview_mode:
            self.cancel_preview()
            return
        
        print(f"  Skipping {self.current_subject} {self.current_sequence}")
        self.load_next_file()
    
    def load_next_file(self):
        """Load the next file in the queue."""
        self.current_file_index += 1
        
        if self.current_file_index >= len(self.file_list):
            print("\n" + "=" * 60)
            print("ALL FILES PROCESSED!")
            print("=" * 60)
            plt.close(self.fig)
            return
        
        # Exit preview mode if active
        if self.preview_mode:
            self.exit_preview_mode()
        
        # Reset tool mode to seed
        self.tool_mode = 'seed'
        self.brush_active = False
        self.last_brush_pos = None
        if hasattr(self, 'btn_tool') and self.btn_tool is not None:
            self.btn_tool.label.set_text('Seed: Grow')
        if self.brush_cursor is not None:
            self.brush_cursor.set_visible(False)
        self.update_tool_indicator()
        
        # Get next file info
        filepath, condition, subject_id, sequence = self.file_list[self.current_file_index]
        
        # Load it
        self.load_nifti(filepath, condition, subject_id, sequence)
        
        # Update slice slider range and value
        if self.slice_slider is not None:
            self.slice_slider.valmax = max(0, self.num_slices - 1)
            self.slice_slider.ax.set_xlim(0, max(1, self.num_slices - 1))
            self.slice_slider.set_val(self.current_slice_idx)
            # Update sharpest marker
            for line in self.ax_slice_slider.lines[:]:
                line.remove()
            if self.num_slices > 1:
                self.ax_slice_slider.axvline(x=self.sharpest_slice_idx, color='red',
                                            linestyle='--', linewidth=1.5, alpha=0.7)
        
        # Reset zoom to full view
        if self.zoom_base_xlim is not None:
            self.ax_image.set_xlim(self.zoom_base_xlim)
            self.ax_image.set_ylim(self.zoom_base_ylim)
        
        # Update display
        overlay = self.create_overlay_image()
        self.img_display.set_data(overlay)
        self.update_display()
    
    def load_current_file(self):
        """Load the current file (used for initial load)."""
        if self.current_file_index >= len(self.file_list):
            print("No files to process!")
            return False
        
        filepath, condition, subject_id, sequence = self.file_list[self.current_file_index]
        self.load_nifti(filepath, condition, subject_id, sequence)
        return True
    
    def create_output_path(self, input_path: str) -> str:
        """
        Create output path mirroring input structure.
        Data/Healthy/... -> Data_s/Healthy/...
        """
        # Split path into components
        path_parts = input_path.split(os.sep)
        
        # Find 'Data' directory and replace with 'Data_s'
        for i, part in enumerate(path_parts):
            if part == 'Data':
                path_parts[i] = 'Data_s'
                break
        
        output_path = os.sep.join(path_parts)
        
        # Create directory if needed
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        
        return output_path
    
    def apply_mask_to_volume(self, use_processed: bool = False) -> np.ndarray:
        """
        Apply 2D mask to entire 4D volume.
        Mask is applied to same (x, y) positions across all z slices and timepoints.
        Pixels outside mask are set to 0.
        
        Parameters
        ----------
        use_processed : bool
            If True, use the processed (smoothed) mask. Otherwise use raw combined mask.
        """
        masked_data = self.data_4d.copy()
        
        # Choose which mask to use
        mask = self.processed_mask if use_processed else self.combined_mask
        
        if mask is None:
            return masked_data
        
        # Apply mask: where mask is False, set to 0
        # Mask shape is (height, width), data is (z, height, width, t)
        for z in range(masked_data.shape[0]):
            for t in range(masked_data.shape[3]):
                masked_data[z, :, :, t] = np.where(
                    mask,
                    masked_data[z, :, :, t],
                    0
                )
        
        return masked_data
    
    def save_nifti(self, data: np.ndarray, output_path: str):
        """Save data as NIfTI file, preserving original header/affine."""
        # Handle the case where we added a dimension
        if self.nifti_img.get_fdata().ndim == 3 and data.shape[3] == 1:
            data = data[:, :, :, 0]
        
        # Create new NIfTI image with original affine and header
        new_img = nib.Nifti1Image(data, self.affine, self.header)
        
        # Determine compression from output path
        if output_path.endswith('.nii.gz'):
            nib.save(new_img, output_path)
        elif output_path.endswith('.nii'):
            nib.save(new_img, output_path)
        else:
            # Match input format
            if self.input_path.endswith('.nii.gz'):
                output_path = output_path + '.nii.gz' if not output_path.endswith('.nii.gz') else output_path
            nib.save(new_img, output_path)
    
    def run(self):
        """
        Run the interactive segmentation GUI.
        Auto-scans the data directory and processes files sequentially.
        """
        # Scan for files
        print("\n" + "=" * 60)
        print("INTERACTIVE ROI SEGMENTATION")
        print("=" * 60)
        print(f"Scanning directory: {self.data_dir}")
        
        self.file_list = self.scanner.scan()
        
        if not self.file_list:
            print("No files found! Check your data directory structure.")
            print("Expected: Data/Healthy/XXX/dwi/fse_t1.nii")
            print("          Data/Osteoporosis/XXX/dwi/fse_t2.nii")
            return
        
        self.scanner.print_summary()
        
        # Load first file
        self.current_file_index = 0
        if not self.load_current_file():
            return
        
        # Create figure
        self.fig = plt.figure(figsize=(14, 12))
        self.fig.suptitle('Interactive ROI Segmentation', fontsize=14, fontweight='bold')
        
        # Image axes (adjusted for more controls)
        self.ax_image = self.fig.add_axes([0.1, 0.30, 0.8, 0.58])
        
        # Display image
        overlay = self.create_overlay_image()
        self.img_display = self.ax_image.imshow(overlay, origin='lower', aspect='equal')
        self.ax_image.axis('off')
        
        # Store base zoom limits
        self.zoom_base_xlim = self.ax_image.get_xlim()
        self.zoom_base_ylim = self.ax_image.get_ylim()
        
        # Progress info (top right)
        self.info_text = self.fig.text(
            0.98, 0.95, 
            f"File {self.current_file_index + 1} of {len(self.file_list)}",
            fontsize=12, fontweight='bold',
            ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        )
        
        # Tool mode indicator (top left)
        self.tool_indicator = self.fig.text(
            0.12, 0.95,
            'SEED GROW',
            fontsize=12, fontweight='bold', color='red',
            ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )
        
        # Slider for slice selection (topmost slider)
        self.ax_slice_slider = self.fig.add_axes([0.25, 0.22, 0.5, 0.025])
        self.slice_slider = Slider(
            self.ax_slice_slider, 'Slice',
            0, max(0, self.num_slices - 1),
            valinit=self.current_slice_idx,
            valstep=1
        )
        self.slice_slider.on_changed(self.on_slice_change)
        # Add marker for sharpest slice
        if self.num_slices > 1:
            sharpest_pos = self.sharpest_slice_idx / max(1, self.num_slices - 1)
            self.ax_slice_slider.axvline(x=self.sharpest_slice_idx, color='red', 
                                         linestyle='--', linewidth=1.5, alpha=0.7)
        
        # Slider for tolerance
        self.ax_slider = self.fig.add_axes([0.25, 0.17, 0.5, 0.025])
        self.slider = Slider(
            self.ax_slider, 'Tolerance', 
            0.01, 0.5, 
            valinit=self.tolerance,
            valstep=0.005
        )
        self.slider.on_changed(self.on_slider_change)
        
        # Slider for brush size
        self.ax_brush_slider = self.fig.add_axes([0.25, 0.12, 0.5, 0.025])
        self.brush_slider = Slider(
            self.ax_brush_slider, 'Brush Size',
            5, 50,
            valinit=self.brush_radius,
            valstep=1
        )
        self.brush_slider.on_changed(self.on_brush_size_change)
        
        # Buttons row (tool controls)
        ax_tool = self.fig.add_axes([0.1, 0.05, 0.15, 0.04])
        self.btn_tool = Button(ax_tool, 'Seed: Grow')
        self.btn_tool.on_clicked(self.cycle_tool_mode)
        
        ax_undo = self.fig.add_axes([0.27, 0.05, 0.12, 0.04])
        self.btn_undo = Button(ax_undo, 'Undo Last')
        self.btn_undo.on_clicked(self.on_undo)
        
        ax_clear = self.fig.add_axes([0.41, 0.05, 0.12, 0.04])
        self.btn_clear = Button(ax_clear, 'Clear All')
        self.btn_clear.on_clicked(self.on_clear)
        
        # Buttons row (navigation)
        ax_skip = self.fig.add_axes([0.6, 0.05, 0.12, 0.04])
        self.btn_skip = Button(ax_skip, 'Skip')
        self.btn_skip.on_clicked(self.on_skip)
        
        ax_save = self.fig.add_axes([0.74, 0.05, 0.15, 0.04])
        self.btn_save = Button(ax_save, 'Save & Next')
        self.btn_save.on_clicked(self.on_save)
        
        # About button (top right corner)
        ax_about = self.fig.add_axes([0.92, 0.96, 0.06, 0.03])
        self.btn_about = Button(ax_about, 'About')
        self.btn_about.on_clicked(self.show_about)
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('button_release_event', self.on_mouse_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        
        # Instructions
        instructions = (
            "• Slice slider: Select slice to view (red line = sharpest)\n"
            "• Tool modes: Seed Grow → Brush Add → Brush Subtract\n"
            "• ROI applies to ALL slices when saved"
        )
        self.fig.text(0.02, 0.005, instructions, fontsize=7, 
                     verticalalignment='bottom', family='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Initial display update
        self.update_display()
        
        print("\nControls:")
        print("  - Seed Grow: Click to grow regions by intensity")
        print("  - Brush Add: Paint to add areas (green cursor)")
        print("  - Brush Subtract: Paint to remove areas (cyan cursor)")
        print("  - Mouse wheel to zoom in/out")
        print("  - 'Save & Next' to preview and save")
        print("=" * 60 + "\n")
        
        plt.show()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Interactive ROI Segmentation for Foot MRI'
    )
    parser.add_argument(
        '--data_dir', '-d', type=str, default='Data',
        help='Path to Data directory (default: Data)'
    )
    
    args = parser.parse_args()
    
    segmenter = InteractiveROISegmenter(data_dir=args.data_dir)
    segmenter.run()


if __name__ == "__main__":
    main()