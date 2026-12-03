#!/usr/bin/env python3
"""
Clamped region growing (Marco-style BFS), shared by seed-sensitivity batch runs.

Copyright (c) 2024 Paolo Fazzini
"""

from collections import deque

import numpy as np
from scipy.ndimage import binary_fill_holes


def normalize_slice(image: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D slice to [0, 1]."""
    img_min, img_max = float(image.min()), float(image.max())
    if img_max - img_min > 0:
        return (image - img_min) / (img_max - img_min)
    return np.zeros_like(image, dtype=np.float32)


class RegionGrower:
    """4-connected BFS region growing on a normalized 2D image."""

    def __init__(self, image: np.ndarray, tolerance: float = 0.1):
        self.image = np.asarray(image, dtype=np.float64)
        self.tolerance = float(tolerance)
        self.height, self.width = self.image.shape

    def grow_from_seed(
        self,
        seed_y: int,
        seed_x: int,
        clamp_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Grow region from seed. Neighbors are only explored inside *clamp_mask*
        when provided (full annotation polygon); intensity rule unchanged.
        """
        mask = np.zeros((self.height, self.width), dtype=bool)
        if not (0 <= seed_y < self.height and 0 <= seed_x < self.width):
            return mask
        if clamp_mask is not None and not clamp_mask[seed_y, seed_x]:
            return mask

        seed_intensity = self.image[seed_y, seed_x]
        visited = np.zeros((self.height, self.width), dtype=bool)
        queue = deque([(seed_y, seed_x)])
        visited[seed_y, seed_x] = True

        while queue:
            y, x = queue.popleft()
            if abs(self.image[y, x] - seed_intensity) <= self.tolerance:
                mask[y, x] = True
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < self.height and 0 <= nx < self.width):
                        continue
                    if visited[ny, nx]:
                        continue
                    if clamp_mask is not None and not clamp_mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        return binary_fill_holes(mask)