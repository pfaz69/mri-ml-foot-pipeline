"""
Interactive ROI Segmentation Tool for Foot MRI
==============================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Interactive GUI to segment regions of interest from 4D NIfTI MRI data.

Features:
- Auto-scans Data/Healthy and Data/Osteoporosis directories
- Processes all subjects (XXX format) sequentially
- Slice selection with sharpest slice indicator
- Click to place seed points for region growing
- Brush tools for adding/subtracting from mask
- 5 different segmentation types (A-E) with distinct colors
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
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, label as ndimage_label
from scipy.interpolate import splprep, splev
from collections import deque
import warnings

from region_growing import RegionGrower
warnings.filterwarnings('ignore')

# Version and copyright info
__version__ = "2.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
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
# Segmentation Types Configuration
# =============================================================================

# Segmentation types with labels and colors (RGB 0-1)
# Labels can be changed here - they will be used in filenames
SEGMENTATION_TYPES = {
    'A': {'label': 'A', 'color': [1.0, 0.0, 0.0]},      # Red
    'B': {'label': 'B', 'color': [0.0, 1.0, 0.0]},      # Green
    'C': {'label': 'C', 'color': [0.0, 0.0, 1.0]},      # Blue
    'D': {'label': 'D', 'color': [0.0, 1.0, 1.0]},      # Cyan
    'E': {'label': 'E', 'color': [1.0, 0.0, 1.0]},      # Magenta
}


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
    """Scan Data directory for NIfTI files to process."""
    
    def __init__(self, data_dir: str = 'Data'):
        self.data_dir = data_dir
        self.files = []
    
    def scan(self) -> list:
        """
        Scan for NIfTI files in expected directory structure.
        Returns list of tuples: (filepath, condition, subject_id, sequence)
        """
        self.files = []
        
        for condition in ['Healthy', 'Osteoporosis']:
            condition_path = os.path.join(self.data_dir, condition)
            if not os.path.exists(condition_path):
                continue
            
            # Find all subject directories (3-digit format)
            subject_dirs = []
            for item in os.listdir(condition_path):
                item_path = os.path.join(condition_path, item)
                if os.path.isdir(item_path) and re.match(r'^\d{3}$', item):
                    subject_dirs.append(item)
            
            subject_dirs.sort()
            
            for subject_id in subject_dirs:
                dwi_path = os.path.join(condition_path, subject_id, 'dwi')
                if not os.path.exists(dwi_path):
                    continue
                
                # Look for T1 and T2 files
                for sequence in ['t1', 't2']:
                    patterns = [
                        f'fse_{sequence}.nii',
                        f'fse_{sequence}.nii.gz',
                        f'FSE_{sequence.upper()}.nii',
                        f'FSE_{sequence.upper()}.nii.gz',
                    ]
                    
                    for pattern in patterns:
                        filepath = os.path.join(dwi_path, pattern)
                        if os.path.exists(filepath):
                            self.files.append((
                                filepath, 
                                condition, 
                                subject_id, 
                                sequence.upper()
                            ))
                            break
        
        return self.files
    
    def print_summary(self):
        """Print summary of found files."""
        print(f"\nFound {len(self.files)} files to process:")
        for filepath, condition, subject_id, sequence in self.files:
            print(f"  [{condition}] {subject_id} - {sequence}")
        print("")


class InteractiveROISegmenter:
    """
    Interactive GUI for ROI segmentation of 4D NIfTI data.
    Auto-scans Data directory and processes files sequentially.
    Supports 5 different segmentation types with distinct colors.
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
        
        # Segmentation types configuration
        self.seg_types = list(SEGMENTATION_TYPES.keys())
        self.seg_labels = [SEGMENTATION_TYPES[k]['label'] for k in self.seg_types]
        self.seg_colors = {k: SEGMENTATION_TYPES[k]['color'] for k in self.seg_types}
        
        # Current segmentation type (None = not selected)
        self.current_seg_type = None
        
        # ROI state - separate masks for each segmentation type
        self.masks = {seg_type: None for seg_type in self.seg_types}
        self.seed_points = {seg_type: [] for seg_type in self.seg_types}
        
        # Track if any modifications were made (for unsaved changes warning)
        self.has_unsaved_changes = False
        
        # Track which masks have been saved
        self.saved_masks = {seg_type: False for seg_type in self.seg_types}
        
        # Processed masks (after smoothing) for each type
        self.processed_masks = {seg_type: None for seg_type in self.seg_types}
        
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
        self.ax_radio = None
        self.ax_buttons = {}
        self.slider = None
        self.brush_slider = None
        self.slice_slider = None
        self.radio_buttons = None
        self.img_display = None
        self.mask_overlay = None
        self.seed_markers = []
        self.contour_artists = []  # For drawing smooth contours in preview
        self.brush_cursor = None  # Circle showing brush size
        self.info_text = None
        self.preview_text = None
        self.tool_indicator = None  # Shows current tool mode
        self.seg_type_indicator = None  # Shows current segmentation type
        
        # Zoom state
        self.zoom_base_xlim = None
        self.zoom_base_ylim = None
        self.zoom_factor = 1.0
        
        # Settings
        self.tolerance = 0.1  # Initial tolerance
        self.overlay_alpha = 0.4
        self.preview_color = [0, 1, 0]  # Green for preview
    
    def get_current_mask(self) -> np.ndarray:
        """Get the mask for the currently selected segmentation type."""
        if self.current_seg_type is None:
            return None
        return self.masks[self.current_seg_type]
    
    def set_current_mask(self, mask: np.ndarray):
        """Set the mask for the currently selected segmentation type."""
        if self.current_seg_type is not None:
            self.masks[self.current_seg_type] = mask
    
    def get_current_color(self) -> list:
        """Get the color for the currently selected segmentation type."""
        if self.current_seg_type is None:
            return [1, 0, 0]  # Default red
        return self.seg_colors[self.current_seg_type]
    
    def initialize_masks(self):
        """Initialize empty masks for all segmentation types."""
        shape = self.display_image.shape
        for seg_type in self.seg_types:
            self.masks[seg_type] = np.zeros(shape, dtype=bool)
            self.seed_points[seg_type] = []
            self.processed_masks[seg_type] = None
            self.saved_masks[seg_type] = False
        self.has_unsaved_changes = False
    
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
        
        # Reset ROI state - initialize masks for all types
        self.initialize_masks()
        
        # Select first segmentation type (A) by default
        self.current_seg_type = self.seg_types[0]
        
        # Update Save button state
        self.update_save_button_state()
    
    def grow_region_at_seed(self, seed_y: int, seed_x: int) -> np.ndarray:
        """Grow region from seed point with current tolerance."""
        grower = RegionGrower(self.normalized_image, self.tolerance)
        return grower.grow_from_seed(seed_y, seed_x)
    
    def regrow_all_regions(self):
        """Regrow all regions for current segmentation type with current tolerance."""
        if self.current_seg_type is None:
            return
        
        seeds = self.seed_points[self.current_seg_type]
        new_mask = np.zeros(self.display_image.shape, dtype=bool)
        
        for (seed_y, seed_x) in seeds:
            region_mask = self.grow_region_at_seed(seed_y, seed_x)
            new_mask |= region_mask
        
        self.masks[self.current_seg_type] = new_mask
    
    def create_overlay_image(self) -> np.ndarray:
        """Create RGB image with all mask overlays (each type in its color)."""
        # Normalize display image for visualization
        display_norm = self.normalize_image(self.display_image)
        
        # Create RGB image
        rgb = np.stack([display_norm, display_norm, display_norm], axis=-1)
        
        # Apply overlay for each segmentation type
        for seg_type in self.seg_types:
            mask = self.masks[seg_type]
            if mask is not None and mask.any():
                color = self.seg_colors[seg_type]
                for c in range(3):
                    rgb[:, :, c] = np.where(
                        mask,
                        (1 - self.overlay_alpha) * rgb[:, :, c] + self.overlay_alpha * color[c],
                        rgb[:, :, c]
                    )
        
        return rgb
    
    def update_display(self):
        """Update the displayed image with current mask overlay."""
        overlay = self.create_overlay_image()
        self.img_display.set_data(overlay)
        
        # Update seed markers - show all seeds for all types
        for marker in self.seed_markers:
            marker.remove()
        self.seed_markers = []
        
        for seg_type in self.seg_types:
            color = self.seg_colors[seg_type]
            edge_color = [min(1, c + 0.3) for c in color]  # Lighter version
            for seed_y, seed_x in self.seed_points[seg_type]:
                marker = Circle((seed_x, seed_y), radius=5, fill=False, 
                              edgecolor=edge_color, linewidth=2)
                self.ax_image.add_patch(marker)
                self.seed_markers.append(marker)
        
        # Build info string
        condition_str = self.current_condition or "Unknown"
        subject_str = self.current_subject or "???"
        sequence_str = self.current_sequence or "?"
        
        # Slice info
        slice_str = f"Slice {self.current_slice_idx}/{self.num_slices-1}"
        if self.current_slice_idx == self.sharpest_slice_idx:
            slice_str += " (sharpest)"
        
        # Count total area across all masks
        total_area = sum(m.sum() for m in self.masks.values() if m is not None)
        
        self.ax_image.set_title(
            f'[{condition_str}] Subject {subject_str} - {sequence_str} | {slice_str}\n'
            f'Total Area: {total_area:,} px | Tolerance: {self.tolerance:.3f}',
            fontsize=11, fontweight='bold'
        )
        
        # Update progress info text
        if self.info_text is not None:
            progress = f"File {self.current_file_index + 1} of {len(self.file_list)}"
            self.info_text.set_text(progress)
        
        # Update segmentation type indicator
        self.update_seg_type_indicator()
        
        self.fig.canvas.draw_idle()
    
    def update_seg_type_indicator(self):
        """Update the segmentation type indicator."""
        if self.seg_type_indicator is not None:
            if self.current_seg_type is not None:
                label = SEGMENTATION_TYPES[self.current_seg_type]['label']
                color = self.seg_colors[self.current_seg_type]
                self.seg_type_indicator.set_text(f'Type: {label}')
                self.seg_type_indicator.set_color(color)
                self.seg_type_indicator.set_bbox(dict(boxstyle='round', facecolor='black', alpha=0.8))
            else:
                self.seg_type_indicator.set_text('Type: None')
                self.seg_type_indicator.set_color('gray')
                self.seg_type_indicator.set_bbox(dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    def update_save_button_state(self):
        """Update Save button enabled/disabled state."""
        if hasattr(self, 'btn_save') and self.btn_save is not None:
            # Save is enabled only if a segmentation type is selected AND there are unsaved changes
            can_save = (self.current_seg_type is not None and self.has_unsaved_changes)
            
            # Visual feedback for disabled state
            if can_save:
                self.btn_save.color = 'lightgreen'
                self.btn_save.hovercolor = 'palegreen'
            else:
                self.btn_save.color = 'lightgray'
                self.btn_save.hovercolor = 'lightgray'
            
            self.fig.canvas.draw_idle()
    
    def on_radio_change(self, label):
        """Handle radio button selection change."""
        # Find the segmentation type key from the label
        for seg_type, config in SEGMENTATION_TYPES.items():
            if config['label'] == label:
                self.current_seg_type = seg_type
                break
        
        print(f"  Selected segmentation type: {label}")
        
        # Update displays
        self.update_seg_type_indicator()
        self.update_tool_indicator()
        self.update_display()
    
    def on_click(self, event):
        """Handle mouse click to add seed point or start brushing."""
        if event.inaxes != self.ax_image:
            return
        if event.button != 1:  # Left click only
            return
        
        # Ignore clicks in preview mode
        if self.preview_mode:
            return
        
        # Ignore if no segmentation type selected
        if self.current_seg_type is None:
            print("  Please select a segmentation type first (A-E)")
            return
        
        # Get coordinates (matplotlib gives x, y but image is row, col)
        x, y = int(round(event.xdata)), int(round(event.ydata))
        
        # Check bounds
        if not (0 <= y < self.display_image.shape[0] and 
                0 <= x < self.display_image.shape[1]):
            return
        
        # Mark as having unsaved changes
        self.has_unsaved_changes = True
        self.update_save_button_state()
        
        if self.tool_mode in ['brush_add', 'brush_sub']:
            # Start brushing
            self.brush_active = True
            self.last_brush_pos = (y, x)
            self.brush_at_position(y, x)
            self.update_display()
        else:
            # Add seed and grow region
            print(f"  Seed point added at ({y}, {x}) for type {self.current_seg_type}")
            self.seed_points[self.current_seg_type].append((y, x))
            region_mask = self.grow_region_at_seed(y, x)
            
            # Add to current mask
            if self.masks[self.current_seg_type] is None:
                self.masks[self.current_seg_type] = region_mask
            else:
                self.masks[self.current_seg_type] |= region_mask
            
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
            if self.current_seg_type is None:
                return
                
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
        if self.current_seg_type is None:
            return
        
        if self.masks[self.current_seg_type] is None:
            self.masks[self.current_seg_type] = np.zeros(self.display_image.shape, dtype=bool)
        
        # Create circular brush mask
        h, w = self.masks[self.current_seg_type].shape
        yy, xx = np.ogrid[:h, :w]
        brush_mask = ((yy - y)**2 + (xx - x)**2) <= self.brush_radius**2
        
        if self.tool_mode == 'brush_add':
            # Add to mask
            self.masks[self.current_seg_type][brush_mask] = True
        else:  # brush_sub
            # Remove from mask
            self.masks[self.current_seg_type][brush_mask] = False
        
        # Mark as having unsaved changes
        self.has_unsaved_changes = True
        self.update_save_button_state()
    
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
            # Show brush cursor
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
                self.tool_indicator.set_color('yellow')
                self.tool_indicator.set_bbox(dict(boxstyle='round', facecolor='black', alpha=0.8))
    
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
        if self.current_seg_type is not None and self.seed_points[self.current_seg_type]:
            self.regrow_all_regions()
            self.update_display()
    
    def on_undo(self, event):
        """Remove last seed point and regrow for current segmentation type."""
        if self.current_seg_type is None:
            print("  Select a segmentation type first")
            return
        
        if self.seed_points[self.current_seg_type]:
            removed = self.seed_points[self.current_seg_type].pop()
            print(f"  Undone seed at {removed} for type {self.current_seg_type}")
            
            # Regrow mask from remaining seeds
            self.regrow_all_regions()
            self.update_display()
    
    def on_clear(self, event):
        """Clear ROI for current segmentation type."""
        if self.current_seg_type is None:
            print("  Select a segmentation type first")
            return
        
        self.seed_points[self.current_seg_type] = []
        self.masks[self.current_seg_type] = np.zeros(self.display_image.shape, dtype=bool)
        print(f"  Cleared ROI for type {self.current_seg_type}")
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
• 5 segmentation types with distinct colors
• Smooth boundary generation
• Batch processing support"""
        
        messagebox.showinfo("About", about_text)
        root.destroy()
    
    def on_save(self, event):
        """Save all non-empty masks for current slice."""
        # Check if save is allowed
        if self.current_seg_type is None:
            print("  Please select a segmentation type first")
            return
        
        if not self.has_unsaved_changes:
            print("  No changes to save")
            return
        
        # Process and save each non-empty mask
        saved_count = 0
        
        for seg_type in self.seg_types:
            mask = self.masks[seg_type]
            if mask is not None and mask.any():
                # Process the mask (smooth, fill holes)
                print(f"  Processing mask for type {seg_type}...")
                processed_mask, _, num_regions = self.mask_processor.process(mask)
                self.processed_masks[seg_type] = processed_mask
                
                if num_regions > 0:
                    # Create output path with slice and type info
                    output_path = self.create_output_path_with_type(seg_type)
                    
                    # Check if file exists
                    if os.path.exists(output_path):
                        if not self.confirm_overwrite(output_path):
                            print(f"  Skipped saving {seg_type} (user cancelled)")
                            continue
                    
                    # Apply mask to volume and save
                    masked_data = self.apply_mask_to_volume(processed_mask)
                    self.save_nifti(masked_data, output_path, seg_type=seg_type)
                    
                    print(f"  Saved type {seg_type} to: {output_path}")
                    self.saved_masks[seg_type] = True
                    saved_count += 1
        
        if saved_count > 0:
            self.has_unsaved_changes = False
            self.update_save_button_state()
            print(f"  Saved {saved_count} mask(s)")
        else:
            print("  No masks to save (all empty)")
    
    def confirm_overwrite(self, filepath: str) -> bool:
        """Ask user to confirm overwriting existing file."""
        import tkinter as tk
        from tkinter import messagebox
        
        root = tk.Tk()
        root.withdraw()
        
        filename = os.path.basename(filepath)
        result = messagebox.askyesno(
            "File Exists",
            f"File '{filename}' already exists.\n\nDo you want to overwrite it?"
        )
        
        root.destroy()
        return result
    
    def on_next(self, event):
        """Move to next file, with unsaved changes warning."""
        if self.has_unsaved_changes:
            if not self.confirm_discard_changes():
                return
        
        self.load_next_file()
    
    def confirm_discard_changes(self) -> bool:
        """Ask user to confirm discarding unsaved changes."""
        import tkinter as tk
        from tkinter import messagebox
        
        root = tk.Tk()
        root.withdraw()
        
        result = messagebox.askyesno(
            "Unsaved Changes",
            "You have unsaved changes.\n\nDo you want to discard them and continue?"
        )
        
        root.destroy()
        return result
    
    def create_output_path_with_type(self, seg_type: str) -> str:
        """
        Create output path with slice and segmentation type info.
        Format: Data_s/Healthy/001/dwi/fse_t1_slice05_A.nii
        """
        # Get the label for this segmentation type
        label = SEGMENTATION_TYPES[seg_type]['label']
        
        # Split input path
        dir_path = os.path.dirname(self.input_path)
        filename = os.path.basename(self.input_path)
        
        # Remove extension
        if filename.endswith('.nii.gz'):
            base_name = filename[:-7]
            ext = '.nii.gz'
        elif filename.endswith('.nii'):
            base_name = filename[:-4]
            ext = '.nii'
        else:
            base_name = filename
            ext = '.nii'
        
        # Create new filename with slice and type
        new_filename = f"{base_name}_slice{self.current_slice_idx:02d}_{label}{ext}"
        
        # Replace Data with Data_s in path
        path_parts = dir_path.split(os.sep)
        for i, part in enumerate(path_parts):
            if part == 'Data':
                path_parts[i] = 'Data_s'
                break
        
        output_dir = os.sep.join(path_parts)
        os.makedirs(output_dir, exist_ok=True)
        
        return os.path.join(output_dir, new_filename)
    
    def apply_mask_to_volume(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply 2D mask to entire 4D volume.
        Pixels outside mask are set to 0.
        """
        masked_data = self.data_4d.copy()
        
        if mask is None:
            return masked_data
        
        # Apply mask: where mask is False, set to 0
        for z in range(masked_data.shape[0]):
            for t in range(masked_data.shape[3]):
                masked_data[z, :, :, t] = np.where(
                    mask,
                    masked_data[z, :, :, t],
                    0
                )
        
        return masked_data
    
    def save_nifti(self, data: np.ndarray, output_path: str, seg_type: str = None):
        """Save data as NIfTI file, preserving original header/affine and adding metadata."""
        # Handle the case where we added a dimension
        if self.nifti_img.get_fdata().ndim == 3 and data.shape[3] == 1:
            data = data[:, :, :, 0]
        
        # Create new NIfTI image with original affine and header
        new_img = nib.Nifti1Image(data, self.affine, self.header)
        
        # Add metadata to descrip field (max 80 chars)
        seg_label = SEGMENTATION_TYPES[seg_type]['label'] if seg_type else ''
        descrip = f"ROI Seg Tool v{__version__} - {__author__} - Type:{seg_label}"
        new_img.header['descrip'] = descrip[:80].encode('utf-8')
        
        nib.save(new_img, output_path)
    
    def load_next_file(self):
        """Load the next file in the queue."""
        self.current_file_index += 1
        
        if self.current_file_index >= len(self.file_list):
            print("\n" + "=" * 60)
            print("ALL FILES PROCESSED!")
            print("=" * 60)
            plt.close(self.fig)
            return
        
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
        
        # Reset radio buttons - select first type (A) by default
        self.current_seg_type = self.seg_types[0]
        if self.radio_buttons is not None:
            self.radio_buttons.set_active(0)
        
        # Reset zoom to full view
        if self.zoom_base_xlim is not None:
            self.ax_image.set_xlim(self.zoom_base_xlim)
            self.ax_image.set_ylim(self.zoom_base_ylim)
        
        # Update display
        overlay = self.create_overlay_image()
        self.img_display.set_data(overlay)
        self.update_display()
        self.update_save_button_state()
    
    def load_current_file(self):
        """Load the current file (used for initial load)."""
        if self.current_file_index >= len(self.file_list):
            print("No files to process!")
            return False
        
        filepath, condition, subject_id, sequence = self.file_list[self.current_file_index]
        self.load_nifti(filepath, condition, subject_id, sequence)
        return True
    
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
        
        # Create figure (wider to accommodate radio buttons on right)
        self.fig = plt.figure(figsize=(16, 12))
        self.fig.suptitle('Interactive ROI Segmentation', fontsize=14, fontweight='bold')
        
        # Image axes (adjusted for radio buttons on right)
        self.ax_image = self.fig.add_axes([0.08, 0.30, 0.70, 0.58])
        
        # Display image
        overlay = self.create_overlay_image()
        self.img_display = self.ax_image.imshow(overlay, origin='lower', aspect='equal')
        self.ax_image.axis('off')
        
        # Store base zoom limits
        self.zoom_base_xlim = self.ax_image.get_xlim()
        self.zoom_base_ylim = self.ax_image.get_ylim()
        
        # Progress info (top right)
        self.info_text = self.fig.text(
            0.78, 0.95, 
            f"File {self.current_file_index + 1} of {len(self.file_list)}",
            fontsize=12, fontweight='bold',
            ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        )
        
        # Tool mode indicator (top left)
        self.tool_indicator = self.fig.text(
            0.10, 0.95,
            'SEED GROW',
            fontsize=11, fontweight='bold', color='yellow',
            ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.8)
        )
        
        # Segmentation type indicator (next to tool indicator)
        self.seg_type_indicator = self.fig.text(
            0.30, 0.95,
            'Type: None',
            fontsize=11, fontweight='bold', color='gray',
            ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )
        
        # Radio buttons for segmentation type (right side)
        self.ax_radio = self.fig.add_axes([0.82, 0.50, 0.15, 0.35])
        self.ax_radio.set_title('Segmentation\nType', fontsize=11, fontweight='bold')
        
        # Create radio buttons with labels from config
        self.radio_buttons = RadioButtons(
            self.ax_radio, 
            self.seg_labels,
            activecolor='gray'
        )
        
        # Color the radio button labels
        for i, (label, seg_type) in enumerate(zip(self.radio_buttons.labels, self.seg_types)):
            color = self.seg_colors[seg_type]
            label.set_color(color)
            label.set_fontweight('bold')
            label.set_fontsize(12)
        
        self.radio_buttons.on_clicked(self.on_radio_change)
        
        # Slider for slice selection (topmost slider)
        self.ax_slice_slider = self.fig.add_axes([0.20, 0.22, 0.50, 0.025])
        self.slice_slider = Slider(
            self.ax_slice_slider, 'Slice',
            0, max(0, self.num_slices - 1),
            valinit=self.current_slice_idx,
            valstep=1
        )
        self.slice_slider.on_changed(self.on_slice_change)
        # Add marker for sharpest slice
        if self.num_slices > 1:
            self.ax_slice_slider.axvline(x=self.sharpest_slice_idx, color='red', 
                                         linestyle='--', linewidth=1.5, alpha=0.7)
        
        # Slider for tolerance
        self.ax_slider = self.fig.add_axes([0.20, 0.17, 0.50, 0.025])
        self.slider = Slider(
            self.ax_slider, 'Tolerance', 
            0.01, 0.5, 
            valinit=self.tolerance,
            valstep=0.005
        )
        self.slider.on_changed(self.on_slider_change)
        
        # Slider for brush size
        self.ax_brush_slider = self.fig.add_axes([0.20, 0.12, 0.50, 0.025])
        self.brush_slider = Slider(
            self.ax_brush_slider, 'Brush Size',
            5, 50,
            valinit=self.brush_radius,
            valstep=1
        )
        self.brush_slider.on_changed(self.on_brush_size_change)
        
        # Buttons row (tool controls)
        ax_tool = self.fig.add_axes([0.08, 0.05, 0.12, 0.04])
        self.btn_tool = Button(ax_tool, 'Seed: Grow')
        self.btn_tool.on_clicked(self.cycle_tool_mode)
        
        ax_undo = self.fig.add_axes([0.21, 0.05, 0.10, 0.04])
        self.btn_undo = Button(ax_undo, 'Undo Last')
        self.btn_undo.on_clicked(self.on_undo)
        
        ax_clear = self.fig.add_axes([0.32, 0.05, 0.10, 0.04])
        self.btn_clear = Button(ax_clear, 'Clear All')
        self.btn_clear.on_clicked(self.on_clear)
        
        # Buttons row (Save and Next - separate)
        ax_save = self.fig.add_axes([0.50, 0.05, 0.10, 0.04])
        self.btn_save = Button(ax_save, 'Save')
        self.btn_save.on_clicked(self.on_save)
        self.btn_save.color = 'lightgray'  # Initially disabled
        
        ax_next = self.fig.add_axes([0.61, 0.05, 0.10, 0.04])
        self.btn_next = Button(ax_next, 'Next')
        self.btn_next.on_clicked(self.on_next)
        
        # About button (top right corner)
        ax_about = self.fig.add_axes([0.92, 0.92, 0.06, 0.03])
        self.btn_about = Button(ax_about, 'About')
        self.btn_about.on_clicked(self.show_about)
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('button_release_event', self.on_mouse_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        
        # Initial display update
        self.update_display()
        self.update_save_button_state()
        
        # Set radio button to first option visually
        if self.radio_buttons is not None:
            self.radio_buttons.set_active(0)
        
        print("\nControls:")
        print("  - Select segmentation type (A-E) from radio buttons")
        print("  - Seed Grow: Click to grow regions by intensity")
        print("  - Brush Add: Paint to add areas (green cursor)")
        print("  - Brush Subtract: Paint to remove areas (cyan cursor)")
        print("  - Mouse wheel to zoom in/out")
        print("  - Save: Save all non-empty masks")
        print("  - Next: Move to next file")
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