#!/usr/bin/env python3
"""
Data Loading Module
===================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Common functions for loading NIfTI data and masks.
"""

import os
import re
import nibabel as nib
import numpy as np
from scipy import ndimage
from collections import defaultdict
from itertools import combinations

__version__ = "1.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"


class NIfTIDataset:
    """Container for NIfTI subject data."""
    
    def __init__(self):
        self.subjects = []
        self.subject_data = {}
    
    def add_subject(self, subject_id, label, file_name, data):
        if subject_id not in self.subject_data:
            self.subject_data[subject_id] = {'label': label, 't1': None, 't2': None}
        if 'fse_t1' in file_name.lower():
            self.subject_data[subject_id]['t1'] = data
        elif 'fse_t2' in file_name.lower():
            self.subject_data[subject_id]['t2'] = data
        self.subjects.append({'id': subject_id, 'label': label, 'file_name': file_name})


def load_data_from_directory(base_dir='Data'):
    """Load all NIfTI data from directory structure."""
    dataset = NIfTIDataset()
    for condition in ['Healthy', 'Osteoporosis']:
        condition_path = os.path.join(base_dir, condition)
        if not os.path.exists(condition_path):
            continue
        label = 'H' if condition == 'Healthy' else 'O'
        subject_folders = sorted([d for d in os.listdir(condition_path) 
                                  if os.path.isdir(os.path.join(condition_path, d))])
        for subject_folder in subject_folders:
            subject_id = f"{label}_{subject_folder}"
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            if not os.path.exists(dwi_path):
                continue
            nii_files = [f for f in os.listdir(dwi_path) 
                        if (f.endswith('.nii') or f.endswith('.nii.gz')) 
                        and 'slice' not in f.lower()]
            for nii_file in nii_files:
                file_path = os.path.join(dwi_path, nii_file)
                try:
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    dataset.add_subject(subject_id, label, nii_file, data)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    return dataset


def scan_available_masks_all_slices(mask_dir, condition, subject_folder, sequence, seg_types):
    """Scan and return ALL masks organized by slice and type."""
    dwi_path = os.path.join(mask_dir, condition, subject_folder, 'dwi')
    if not os.path.exists(dwi_path):
        return {}
    masks_by_slice = defaultdict(dict)
    for filename in os.listdir(dwi_path):
        if not (filename.endswith('.nii') or filename.endswith('.nii.gz')):
            continue
        pattern = rf'({sequence})_slice(\d+)_([A-E])(\.nii(?:\.gz)?)'
        match = re.match(pattern, filename, re.IGNORECASE)
        if match:
            slice_idx = int(match.group(2))
            seg_type = match.group(3).upper()
            if seg_type in seg_types:
                masks_by_slice[slice_idx][seg_type] = os.path.join(dwi_path, filename)
    return dict(masks_by_slice)


def load_mask_for_slice(filepath, expected_shape):
    """Load a mask file and return as 2D boolean array."""
    try:
        mask_nii = nib.load(filepath)
        mask_data = mask_nii.get_fdata()
        if mask_data.ndim == 4:
            mask_2d = mask_data[0, :, :, 0]
        elif mask_data.ndim == 3:
            mask_2d = mask_data[0, :, :]
        else:
            mask_2d = mask_data
        return mask_2d > 0
    except:
        return None


def get_sharpest_slice(data_4d, candidate_slices, timepoint=0):
    """Find the sharpest slice among candidates using Laplacian variance."""
    if not candidate_slices:
        return None
    if len(candidate_slices) == 1:
        return candidate_slices[0]
    best_slice, best_score = None, -np.inf
    for slice_idx in candidate_slices:
        slice_2d = data_4d[slice_idx, :, :, timepoint]
        laplacian = ndimage.laplace(slice_2d)
        score = np.var(laplacian)
        if score > best_score:
            best_score, best_slice = score, slice_idx
    return best_slice


def generate_all_combinations(types, min_size=1):
    """Generate all combinations of segmentation types."""
    all_combos = []
    for r in range(min_size, len(types) + 1):
        for combo in combinations(types, r):
            all_combos.append(list(combo))
    return all_combos


def get_8_neighbors(x, y, height, width):
    """Get valid 8-connected neighbors for a pixel."""
    neighbors = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < height and 0 <= ny < width:
                neighbors.append((nx, ny))
    return neighbors
