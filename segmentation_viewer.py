#!/usr/bin/env python3
"""
Segmentation Viewer - Verification Tool
========================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

This tool allows verification of saved segmentation files.
It loads original images from Data/ and overlays all saved masks
from Data_s/ with their corresponding colors.

Usage:
    python segmentation_viewer.py
    python segmentation_viewer.py --data_dir Data --mask_dir Data_s
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Version and copyright info
__version__ = "1.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

try:
    import nibabel as nib
except ImportError:
    raise ImportError("nibabel required. Install with: pip install nibabel")


# Segmentation types with colors (must match main program)
SEGMENTATION_TYPES = {
    'A': {'label': 'A', 'color': [1.0, 0.0, 0.0]},      # Red
    'B': {'label': 'B', 'color': [0.0, 1.0, 0.0]},      # Green
    'C': {'label': 'C', 'color': [0.0, 0.0, 1.0]},      # Blue
    'D': {'label': 'D', 'color': [0.0, 1.0, 1.0]},      # Cyan
    'E': {'label': 'E', 'color': [1.0, 0.0, 1.0]},      # Magenta
}


class SegmentationViewer:
    """
    Viewer for verifying saved segmentation files.
    Displays original image with all mask overlays.
    """
    
    def __init__(self, data_dir: str = 'Data', mask_dir: str = 'Data_s'):
        self.data_dir = data_dir
        self.mask_dir = mask_dir
        
        # File groups: each group is (original_file, slice_idx, {type: mask_file})
        self.file_groups = []
        self.current_index = 0
        
        # GUI elements
        self.fig = None
        self.ax_image = None
        self.img_display = None
        self.btn_prev = None
        self.btn_next = None
        self.title_text = None
        self.info_text = None
        
        # Display settings
        self.overlay_alpha = 0.4
    
    def scan_files(self):
        """
        Scan Data_s/ for saved mask files and group them.
        Returns list of tuples: (original_path, slice_idx, {seg_type: mask_path})
        """
        self.file_groups = []
        
        # Dictionary to group files: key = (condition, subject, sequence, slice), value = {type: path}
        groups = defaultdict(dict)
        
        for condition in ['Healthy', 'Osteoporosis']:
            condition_path = os.path.join(self.mask_dir, condition)
            if not os.path.exists(condition_path):
                continue
            
            # Find all subject directories
            for subject_id in os.listdir(condition_path):
                subject_path = os.path.join(condition_path, subject_id)
                if not os.path.isdir(subject_path):
                    continue
                
                dwi_path = os.path.join(subject_path, 'dwi')
                if not os.path.exists(dwi_path):
                    continue
                
                # Find all mask files
                for filename in os.listdir(dwi_path):
                    if not (filename.endswith('.nii') or filename.endswith('.nii.gz')):
                        continue
                    
                    # Parse filename: fse_t1_slice05_A.nii
                    match = re.match(r'(fse_t\d)_slice(\d+)_([A-E])(\.nii(?:\.gz)?)', filename, re.IGNORECASE)
                    if not match:
                        continue
                    
                    sequence = match.group(1).upper()
                    slice_idx = int(match.group(2))
                    seg_type = match.group(3).upper()
                    ext = match.group(4)
                    
                    mask_path = os.path.join(dwi_path, filename)
                    
                    # Build original file path
                    orig_filename = f"{sequence.lower()}{ext}"
                    orig_path = os.path.join(self.data_dir, condition, subject_id, 'dwi', orig_filename)
                    
                    # Also try FSE_T1.nii format
                    if not os.path.exists(orig_path):
                        orig_filename = f"FSE_{sequence[4:]}{ext}"
                        orig_path = os.path.join(self.data_dir, condition, subject_id, 'dwi', orig_filename)
                    
                    # Try without .gz
                    if not os.path.exists(orig_path) and ext == '.nii.gz':
                        orig_filename = f"{sequence.lower()}.nii"
                        orig_path = os.path.join(self.data_dir, condition, subject_id, 'dwi', orig_filename)
                    
                    if not os.path.exists(orig_path):
                        orig_filename = f"fse_{sequence[4:].lower()}.nii"
                        orig_path = os.path.join(self.data_dir, condition, subject_id, 'dwi', orig_filename)
                    
                    key = (condition, subject_id, sequence, slice_idx, orig_path)
                    groups[key][seg_type] = mask_path
        
        # Convert to list
        for (condition, subject_id, sequence, slice_idx, orig_path), masks in sorted(groups.items()):
            self.file_groups.append({
                'condition': condition,
                'subject_id': subject_id,
                'sequence': sequence,
                'slice_idx': slice_idx,
                'original_path': orig_path,
                'masks': masks  # {seg_type: mask_path}
            })
        
        return len(self.file_groups)
    
    def load_and_display(self):
        """Load current file group and display."""
        if not self.file_groups:
            return
        
        group = self.file_groups[self.current_index]
        
        # Load original image
        orig_path = group['original_path']
        slice_idx = group['slice_idx']
        
        if os.path.exists(orig_path):
            orig_nii = nib.load(orig_path)
            orig_data = orig_nii.get_fdata()
            
            # Get the slice
            if orig_data.ndim == 4:
                orig_slice = orig_data[slice_idx, :, :, 0]
            else:
                orig_slice = orig_data[slice_idx, :, :]
        else:
            # If original not found, create empty background
            print(f"  Warning: Original file not found: {orig_path}")
            # Load first mask to get shape
            first_mask_path = list(group['masks'].values())[0]
            mask_nii = nib.load(first_mask_path)
            mask_data = mask_nii.get_fdata()
            if mask_data.ndim == 4:
                orig_slice = np.zeros(mask_data.shape[1:3])
            else:
                orig_slice = np.zeros(mask_data.shape[1:3])
        
        # Normalize original image
        orig_min, orig_max = orig_slice.min(), orig_slice.max()
        if orig_max - orig_min > 0:
            orig_norm = (orig_slice - orig_min) / (orig_max - orig_min)
        else:
            orig_norm = np.zeros_like(orig_slice)
        
        # Create RGB image
        rgb = np.stack([orig_norm, orig_norm, orig_norm], axis=-1)
        
        # Overlay each mask with its color
        mask_info = []
        for seg_type, mask_path in sorted(group['masks'].items()):
            try:
                mask_nii = nib.load(mask_path)
                mask_data = mask_nii.get_fdata()
                
                # Get the slice
                if mask_data.ndim == 4:
                    mask_slice = mask_data[slice_idx, :, :, 0]
                else:
                    mask_slice = mask_data[slice_idx, :, :]
                
                # Create binary mask (where values > 0)
                binary_mask = mask_slice > 0
                
                if binary_mask.any():
                    color = SEGMENTATION_TYPES[seg_type]['color']
                    label = SEGMENTATION_TYPES[seg_type]['label']
                    
                    # Apply overlay
                    for c in range(3):
                        rgb[:, :, c] = np.where(
                            binary_mask,
                            (1 - self.overlay_alpha) * rgb[:, :, c] + self.overlay_alpha * color[c],
                            rgb[:, :, c]
                        )
                    
                    area = binary_mask.sum()
                    mask_info.append(f"{label}: {area:,} px")
                    
            except Exception as e:
                print(f"  Error loading mask {mask_path}: {e}")
        
        # Update display
        self.img_display.set_data(rgb)
        
        # Update title
        title = (f"[{group['condition']}] Subject {group['subject_id']} - {group['sequence']} | "
                f"Slice {slice_idx}\n"
                f"Masks: {', '.join(mask_info) if mask_info else 'None'}")
        self.ax_image.set_title(title, fontsize=11, fontweight='bold')
        
        # Update progress
        self.info_text.set_text(f"File {self.current_index + 1} of {len(self.file_groups)}")
        
        # Update button states (visual feedback)
        self.update_button_states()
        
        self.fig.canvas.draw_idle()
    
    def update_button_states(self):
        """Update button colors based on whether they can be clicked."""
        # Previous button
        if self.current_index <= 0:
            self.btn_prev.color = 'lightgray'
            self.btn_prev.hovercolor = 'lightgray'
        else:
            self.btn_prev.color = '0.85'
            self.btn_prev.hovercolor = '0.95'
        
        # Next button
        if self.current_index >= len(self.file_groups) - 1:
            self.btn_next.color = 'lightgray'
            self.btn_next.hovercolor = 'lightgray'
        else:
            self.btn_next.color = '0.85'
            self.btn_next.hovercolor = '0.95'
    
    def on_prev(self, event):
        """Go to previous file group."""
        if self.current_index > 0:
            self.current_index -= 1
            self.load_and_display()
    
    def on_next(self, event):
        """Go to next file group."""
        if self.current_index < len(self.file_groups) - 1:
            self.current_index += 1
            self.load_and_display()
    
    def show_about(self, event):
        """Show About dialog."""
        import tkinter as tk
        from tkinter import messagebox
        
        root = tk.Tk()
        root.withdraw()
        
        about_text = f"""Segmentation Viewer
Version {__version__}

{__copyright__}
{__license__}

Verification tool for saved segmentation files.
Displays original images with mask overlays."""
        
        messagebox.showinfo("About", about_text)
        root.destroy()
    
    def run(self):
        """Run the viewer GUI."""
        print("\n" + "=" * 60)
        print("SEGMENTATION VIEWER")
        print("=" * 60)
        print(f"Scanning mask directory: {self.mask_dir}")
        
        num_groups = self.scan_files()
        
        if num_groups == 0:
            print("No segmentation files found!")
            print(f"Expected files in: {self.mask_dir}/Healthy/XXX/dwi/fse_t1_sliceNN_X.nii")
            return
        
        print(f"Found {num_groups} file group(s) to display")
        print("=" * 60 + "\n")
        
        # Create figure
        self.fig = plt.figure(figsize=(12, 10))
        self.fig.suptitle('Segmentation Viewer', fontsize=14, fontweight='bold')
        
        # Image axes
        self.ax_image = self.fig.add_axes([0.1, 0.15, 0.8, 0.75])
        self.ax_image.axis('off')
        
        # Initialize with empty image (will be replaced)
        self.img_display = self.ax_image.imshow(np.zeros((100, 100, 3)), origin='lower', aspect='equal')
        
        # Progress info
        self.info_text = self.fig.text(
            0.95, 0.95,
            f"File 1 of {len(self.file_groups)}",
            fontsize=12, fontweight='bold',
            ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        )
        
        # Navigation buttons
        ax_prev = self.fig.add_axes([0.3, 0.03, 0.15, 0.05])
        self.btn_prev = Button(ax_prev, '← Previous')
        self.btn_prev.on_clicked(self.on_prev)
        
        ax_next = self.fig.add_axes([0.55, 0.03, 0.15, 0.05])
        self.btn_next = Button(ax_next, 'Next →')
        self.btn_next.on_clicked(self.on_next)
        
        # About button
        ax_about = self.fig.add_axes([0.92, 0.92, 0.06, 0.03])
        self.btn_about = Button(ax_about, 'About')
        self.btn_about.on_clicked(self.show_about)
        
        # Color legend
        legend_text = "Colors: "
        for seg_type, config in SEGMENTATION_TYPES.items():
            legend_text += f"{config['label']} "
        self.fig.text(0.1, 0.03, legend_text, fontsize=10, va='bottom')
        
        # Add colored boxes for legend
        for i, (seg_type, config) in enumerate(SEGMENTATION_TYPES.items()):
            color = config['color']
            self.fig.patches.append(plt.Rectangle(
                (0.155 + i * 0.04, 0.025), 0.02, 0.02,
                facecolor=color, edgecolor='black', linewidth=0.5,
                transform=self.fig.transFigure
            ))
        
        # Load first file
        self.current_index = 0
        self.load_and_display()
        
        plt.show()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Segmentation Viewer - Verify saved segmentation files'
    )
    parser.add_argument(
        '--data_dir', '-d', type=str, default='Data',
        help='Path to original Data directory (default: Data)'
    )
    parser.add_argument(
        '--mask_dir', '-m', type=str, default='Data_s',
        help='Path to saved masks directory (default: Data_s)'
    )
    
    args = parser.parse_args()
    
    viewer = SegmentationViewer(data_dir=args.data_dir, mask_dir=args.mask_dir)
    viewer.run()


if __name__ == "__main__":
    main()
