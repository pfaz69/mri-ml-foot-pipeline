#!/usr/bin/env python3
"""Load/save seed-sampling domain annotations under Data_sampling/."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage

import matplotlib.pyplot as plt

logger = logging.getLogger("seed_sensitivity")

DOMAIN_JSON_RE = re.compile(
    r"fse_(t1|t2)_slice(\d+)_([A-E])_domain\.json$", re.IGNORECASE
)


def vertices_to_mask(vertices_rc: list, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize a closed polygon from vertices as (row, col)."""
    height, width = shape
    if len(vertices_rc) < 3:
        return np.zeros((height, width), dtype=bool)
    # Path expects (x, y) = (col, row)
    pts = [(float(c), float(r)) for r, c in vertices_rc]
    path = MplPath(pts)
    yy, xx = np.mgrid[0:height, 0:width]
    coords = np.vstack((xx.ravel(), yy.ravel())).T
    inside = path.contains_points(coords)
    return inside.reshape((height, width))


def erode_mask(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return mask.copy()
    structure = np.ones((3, 3), dtype=bool)
    return ndimage.binary_erosion(mask, structure=structure, iterations=k)


def downsample_mask_qc(mask: np.ndarray, factor: int = 4) -> np.ndarray:
    """Low-resolution bitmask for QC preview (uint8 0/255)."""
    if factor < 1:
        factor = 1
    small = mask[::factor, ::factor].astype(np.uint8) * 255
    return small


def domain_annotation_qc_path(json_path: str) -> str:
    return json_path.replace("_domain.json", "_domain_qc.png")


def delete_domain_annotation(json_path: str) -> None:
    """Remove a domain JSON and its paired low-res QC PNG if present."""
    if os.path.isfile(json_path):
        os.remove(json_path)
    qc_path = domain_annotation_qc_path(json_path)
    if os.path.isfile(qc_path):
        os.remove(qc_path)


def save_domain_annotation(
    out_json: str,
    meta: dict[str, Any],
    clamp_mask: np.ndarray,
    erosion_k: int,
    qc_factor: int = 4,
) -> None:
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    qc_path = domain_annotation_qc_path(out_json)
    qc = downsample_mask_qc(clamp_mask, qc_factor)
    plt.imsave(qc_path, qc, cmap="gray", vmin=0, vmax=255)


def load_domain_annotation(json_path: str, erosion_k_override: int | None = None) -> dict[str, Any]:
    """Seed domain uses *erosion_k_override* when given, else the JSON erosion_k (default 3)."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    shape = tuple(data["image_shape"])
    clamp = vertices_to_mask(data["vertices_rc"], shape)
    if erosion_k_override is not None:
        k = int(erosion_k_override)
    else:
        k = int(data.get("erosion_k", 3))
    data["erosion_k"] = k
    seed_domain = erode_mask(clamp, k)
    data["_clamp_mask"] = clamp
    data["_seed_domain"] = seed_domain
    data["_seed_coords"] = np.flatnonzero(seed_domain)
    data["_json_path"] = json_path
    return data


def scan_sampling_domains(
    sampling_dir: str,
    letters: str | None = None,
    erosion_k_override: int | None = None,
) -> dict[tuple[str, str, str], dict[int, dict[str, dict]]]:
    """
    Return nested dict:
      (condition, subject_folder, sequence_upper) -> slice_idx -> letter -> domain record
    sequence_upper is 'T1' or 'T2'. Unreadable JSON files are reported and skipped.
    """
    allowed = set(letters) if letters else set("ABCDE")
    tree: dict[tuple[str, str, str], dict[int, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for condition in ("Healthy", "Osteoporosis"):
        cond_path = os.path.join(sampling_dir, condition)
        if not os.path.isdir(cond_path):
            continue
        for subject in sorted(os.listdir(cond_path)):
            sub_path = os.path.join(cond_path, subject)
            dwi = os.path.join(sub_path, "dwi")
            if not os.path.isdir(dwi):
                continue
            for fname in sorted(os.listdir(dwi)):
                m = DOMAIN_JSON_RE.match(fname)
                if not m:
                    continue
                sequence = m.group(1).upper()
                slice_idx = int(m.group(2))
                letter = m.group(3).upper()
                if letter not in allowed:
                    continue
                path = os.path.join(dwi, fname)
                try:
                    rec = load_domain_annotation(path, erosion_k_override)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.warning("Skipping unreadable annotation %s: %s", path, exc)
                    continue
                key = (condition, subject, sequence)
                tree[key][slice_idx][letter] = rec
    return {k: dict(v) for k, v in tree.items()}