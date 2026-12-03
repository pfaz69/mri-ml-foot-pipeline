#!/usr/bin/env python3
"""Metrics on grown masks for seed-sensitivity analysis (aligned with main_*)."""

from __future__ import annotations

import numpy as np
from itertools import combinations

from data_loading import get_8_neighbors


def calculate_normalized_cross_correlation(curve1, curve2):
    curve1_norm = (curve1 - np.mean(curve1)) / (np.std(curve1) + 1e-10)
    curve2_norm = (curve2 - np.mean(curve2)) / (np.std(curve2) + 1e-10)
    return 1 - np.mean(curve1_norm * curve2_norm)


def metric_intensity_slice(first_image: np.ndarray, mask: np.ndarray) -> float | None:
    vals = first_image[mask]
    if vals.size == 0:
        return None
    return float(np.mean(vals))


def metric_local_diff_slice(first_image: np.ndarray, mask: np.ndarray) -> float | None:
    height, width = first_image.shape
    diffs = []
    for x, y in np.argwhere(mask):
        neighbors = get_8_neighbors(x, y, height, width)
        valid = [(nx, ny) for nx, ny in neighbors if mask[nx, ny]]
        if len(valid) < 3:
            continue
        neighbor_vals = [first_image[nx, ny] for nx, ny in valid]
        diffs.append(abs(first_image[x, y] - np.mean(neighbor_vals)))
    if not diffs:
        return None
    return float(np.mean(diffs))


def metric_ncc_slice(data_slice: np.ndarray, mask: np.ndarray) -> float | None:
    """data_slice shape (H, W, T)."""
    height, width, _ = data_slice.shape
    dissims = []
    for x, y in np.argwhere(mask):
        pixel_curve = data_slice[x, y, :]
        neighbors = get_8_neighbors(x, y, height, width)
        valid = [(nx, ny) for nx, ny in neighbors if mask[nx, ny]]
        if len(valid) < 3:
            continue
        neighbor_curves = np.array([data_slice[nx, ny, :] for nx, ny in valid])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        dissims.append(calculate_normalized_cross_correlation(pixel_curve, avg_neighbor_curve))
    if not dissims:
        return None
    return float(np.mean(dissims))


def compute_slice_metric(
    metric_name: str,
    data_4d: np.ndarray,
    slice_idx: int,
    mask: np.ndarray,
) -> float | None:
    if not mask.any():
        return None
    if metric_name == "intensity":
        return metric_intensity_slice(data_4d[slice_idx, :, :, 0], mask)
    if metric_name == "local_diff":
        return metric_local_diff_slice(data_4d[slice_idx, :, :, 0], mask)
    if metric_name == "ncc":
        return metric_ncc_slice(data_4d[slice_idx, :, :, :], mask)
    raise ValueError(f"Unknown metric: {metric_name}")


def multislice_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def generate_panels(letters: list[str], min_size: int = 1, include_ratios_div: str | None = "E"):
    """
    Panels as in main_*: all combinations of the non-divisor letters (A, D, AD),
    the divisor alone (E), and ratio panels (A/E, D/E, AD/E).
    """
    letters = sorted(set(letters))
    div = include_ratios_div if include_ratios_div in letters else None
    numerators = [ch for ch in letters if ch != div]
    panels: list[tuple[str, list[str], bool]] = []
    for r in range(min_size, len(numerators) + 1):
        for combo in combinations(numerators, r):
            panels.append(("".join(combo), list(combo), False))
    if div:
        panels.append((div, [div], False))
        for r in range(min_size, len(numerators) + 1):
            for combo in combinations(numerators, r):
                panels.append((f"{''.join(combo)}/{div}", list(combo), True))
    return panels