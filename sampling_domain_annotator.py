#!/usr/bin/env python3
"""
Annotate seed-sampling domains: 4-click polygon per slice and letter (A–E).

Saves JSON + low-res QC mask under Data_sampling/ (mirrors Data/ layout).
Seed domain = polygon eroded by k (default 3); growing clamp = full polygon.

Usage:
    python sampling_domain_annotator.py
    python sampling_domain_annotator.py --data-dir Data --sampling-dir Data_sampling --erosion-k 3
"""

from __future__ import annotations

import argparse
import os
import re
import warnings

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon
from matplotlib.widgets import Button, RadioButtons, Slider
from scipy import ndimage

from region_growing import normalize_slice
from sampling_io import (
    delete_domain_annotation,
    load_domain_annotation,
    save_domain_annotation,
    scan_sampling_domains,
    vertices_to_mask,
    erode_mask,
)

warnings.filterwarnings("ignore")

try:
    import nibabel as nib
except ImportError as exc:
    raise ImportError("nibabel required. pip install nibabel") from exc

SEGMENTATION_TYPES = {
    "A": [1.0, 0.0, 0.0],
    "B": [0.0, 1.0, 0.0],
    "C": [0.0, 0.0, 1.0],
    "D": [0.0, 1.0, 1.0],
    "E": [1.0, 0.0, 1.0],
}

_REFERENCE_REL = os.path.join("docs", "assets", "roi-letters-reference-foot.png")


def reference_image_path() -> str | None:
    """Resolve anatomical A–E reference PNG from repo root or script directory."""
    script_root = os.path.dirname(os.path.abspath(__file__))
    for base in (script_root, os.getcwd()):
        path = os.path.join(base, _REFERENCE_REL)
        if os.path.isfile(path):
            return path
    return None


class FileScanner:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.files: list[tuple] = []

    def scan(self) -> list:
        self.files = []
        for condition in ("Healthy", "Osteoporosis"):
            condition_path = os.path.join(self.data_dir, condition)
            if not os.path.isdir(condition_path):
                continue
            for subject_id in sorted(os.listdir(condition_path)):
                if not re.match(r"^\d{3}$", subject_id):
                    continue
                dwi_path = os.path.join(condition_path, subject_id, "dwi")
                if not os.path.isdir(dwi_path):
                    continue
                for sequence in ("t1", "t2"):
                    for pattern in (
                        f"fse_{sequence}.nii",
                        f"fse_{sequence}.nii.gz",
                    ):
                        filepath = os.path.join(dwi_path, pattern)
                        if os.path.exists(filepath):
                            self.files.append(
                                (filepath, condition, subject_id, sequence.upper())
                            )
                            break
        return self.files


class SamplingDomainAnnotator:
    def __init__(
        self,
        data_dir: str = "Data",
        sampling_dir: str = "Data_sampling",
        erosion_k: int = 3,
    ):
        self.data_dir = data_dir
        self.sampling_dir = sampling_dir
        self.erosion_k = erosion_k
        self.scanner = FileScanner(data_dir)
        self.file_list: list = []
        self.file_index = 0

        self.data_4d = None
        self.current_slice = 0
        self.num_slices = 1
        self.sharpest_slice = 0
        self.display_image = None
        self.condition = ""
        self.subject_id = ""
        self.sequence = ""
        self.input_path = ""

        self.current_letter = "A"
        self.polygon_clicks: list[tuple[float, float]] = []
        self.saved_slices: dict[str, set[int]] = {k: set() for k in SEGMENTATION_TYPES}
        self._slice_domains: dict[int, dict[str, dict]] = {}

        self.fig = None
        self.ax = None
        self.img_artist = None
        self.poly_artist = None
        self.click_markers: list = []
        self.letter_radio = None
        self.k_slider = None
        self.save_button = None
        self.clear_button = None
        self.slice_prev_button = None
        self.slice_next_button = None
        self.vol_prev_button = None
        self.vol_next_button = None
        self.save_path_text = None

    def calculate_sharpness(self, img: np.ndarray) -> float:
        return float(np.var(ndimage.laplace(img)))

    def find_sharpest_slice(self, data_4d: np.ndarray) -> int:
        scores = [
            self.calculate_sharpness(data_4d[z, :, :, 0]) for z in range(data_4d.shape[0])
        ]
        return int(np.argmax(scores))

    def load_file(self, index: int):
        if not self.file_list:
            raise RuntimeError("No NIfTI files found under data-dir")
        self.file_index = index % len(self.file_list)
        path, condition, subject, sequence = self.file_list[self.file_index]
        self.input_path = path
        self.condition = condition
        self.subject_id = subject
        self.sequence = sequence

        img = nib.load(path)
        data = img.get_fdata()
        if data.ndim == 3:
            data = data[:, :, :, np.newaxis]
        self.data_4d = data
        self.num_slices = data.shape[0]
        self.sharpest_slice = self.find_sharpest_slice(data)
        self.current_slice = self.sharpest_slice
        self._reload_saved_from_disk()
        self._refresh_slice_image()
        self.polygon_clicks = []
        self._update_title()

    def _volume_key(self) -> tuple[str, str, str]:
        return (self.condition, self.subject_id, self.sequence)

    def _reload_saved_from_disk(self):
        """Populate saved_slices and per-slice domain records from Data_sampling/."""
        self.saved_slices = {k: set() for k in SEGMENTATION_TYPES}
        self._slice_domains = {}
        if not self.condition:
            return
        tree = scan_sampling_domains(self.sampling_dir)
        self._slice_domains = dict(tree.get(self._volume_key(), {}))
        for slice_idx, letters in self._slice_domains.items():
            for letter in letters:
                if letter in self.saved_slices:
                    self.saved_slices[letter].add(slice_idx)

    def _refresh_slice_image(self):
        self.display_image = self.data_4d[self.current_slice, :, :, 0].copy()

    def _output_json_path(self, letter: str | None = None) -> str:
        letter = letter or self.current_letter
        seq = self.sequence.lower()
        slice_str = f"{self.current_slice:02d}"
        dwi = os.path.join(
            self.sampling_dir,
            self.condition,
            self.subject_id,
            "dwi",
        )
        return os.path.join(dwi, f"fse_{seq}_slice{slice_str}_{letter}_domain.json")

    def _save_path_display(self) -> str:
        json_path = os.path.abspath(self._output_json_path())
        root = os.path.abspath(self.sampling_dir)
        return f"Salvataggio: {json_path}  (root: {root})"

    def _update_save_path_label(self):
        if self.save_path_text is not None:
            self.save_path_text.set_text(self._save_path_display())
            self.fig.canvas.draw_idle()

    def _autosave_if_ready(self) -> bool:
        if len(self.polygon_clicks) == 4:
            self._save_current_polygon()
            return True
        return False

    def _go_slice(self, delta: int):
        if delta == 0:
            return
        self._autosave_if_ready()
        self.current_slice = max(0, min(self.num_slices - 1, self.current_slice + delta))
        self._refresh_slice_image()
        self.polygon_clicks = []
        self._redraw()

    def _go_volume(self, delta: int):
        if not self.file_list:
            return
        self._autosave_if_ready()
        self.load_file(self.file_index + delta)
        self._redraw()

    def _save_current_polygon(self):
        if len(self.polygon_clicks) != 4:
            print("Need exactly 4 corners before saving.")
            return
        h, w = self.display_image.shape
        vertices_rc = [(int(round(y)), int(round(x))) for x, y in self.polygon_clicks]
        clamp = vertices_to_mask(vertices_rc, (h, w))
        if not clamp.any():
            print("Empty polygon — adjust corners.")
            return
        meta = {
            "version": 1,
            "condition": self.condition,
            "subject_id": self.subject_id,
            "sequence": self.sequence,
            "slice_index": self.current_slice,
            "letter": self.current_letter,
            "erosion_k": self.erosion_k,
            "vertices_rc": vertices_rc,
            "image_shape": [h, w],
            "source_nifti": self.input_path,
        }
        out_json = self._output_json_path(self.current_letter)
        save_domain_annotation(out_json, meta, clamp, self.erosion_k)
        self.saved_slices[self.current_letter].add(self.current_slice)
        rec = load_domain_annotation(out_json, self.erosion_k)
        self._slice_domains.setdefault(self.current_slice, {})[self.current_letter] = rec
        print(f"Saved {out_json}")
        self.polygon_clicks = []
        self._redraw()

    def _blend_mask_on_rgb(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
        color: list[float],
        alpha: float = 0.35,
        blend: float = 0.35,
    ) -> None:
        for c in range(3):
            rgb[:, :, c] = np.where(
                mask,
                (1 - alpha) * rgb[:, :, c] + alpha * color[c] * blend / 0.35,
                rgb[:, :, c],
            )

    def _overlay_polygon_on_rgb(
        self,
        rgb: np.ndarray,
        vertices_rc: list,
        color: list[float],
        h: int,
        w: int,
    ) -> None:
        clamp = vertices_to_mask(vertices_rc, (h, w))
        seed_dom = erode_mask(clamp, self.erosion_k)
        for mask, blend in ((clamp, 0.25), (seed_dom, 0.45)):
            self._blend_mask_on_rgb(rgb, mask, color, blend=blend)

    def _clear_current_annotation(self):
        out_json = self._output_json_path(self.current_letter)
        if os.path.isfile(out_json):
            delete_domain_annotation(out_json)
            self.saved_slices[self.current_letter].discard(self.current_slice)
            if self.current_slice in self._slice_domains:
                self._slice_domains[self.current_slice].pop(self.current_letter, None)
                if not self._slice_domains[self.current_slice]:
                    del self._slice_domains[self.current_slice]
            print(f"Deleted {out_json}")
        self.polygon_clicks = []
        self._redraw()

    def _redraw(self):
        disp = normalize_slice(self.display_image)
        rgb = np.stack([disp, disp, disp], axis=-1)
        h, w = self.display_image.shape
        slice_saved = self._slice_domains.get(self.current_slice, {})
        editing = len(self.polygon_clicks) > 0
        for letter, rec in slice_saved.items():
            if letter == self.current_letter and editing:
                continue
            self._overlay_polygon_on_rgb(
                rgb, rec["vertices_rc"], SEGMENTATION_TYPES[letter], h, w
            )
        if len(self.polygon_clicks) >= 3:
            verts = [(int(round(y)), int(round(x))) for x, y in self.polygon_clicks]
            color = SEGMENTATION_TYPES[self.current_letter]
            self._overlay_polygon_on_rgb(rgb, verts[:4], color, h, w)
        self.img_artist.set_data(rgb)
        self.img_artist.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        self.ax.set_xlim(-0.5, w - 0.5)
        self.ax.set_ylim(h - 0.5, -0.5)
        for m in self.click_markers:
            m.remove()
        self.click_markers = []
        for x, y in self.polygon_clicks:
            circ = Circle((x, y), radius=4, fill=False, edgecolor="yellow", linewidth=2)
            self.ax.add_patch(circ)
            self.click_markers.append(circ)
        if self.poly_artist is not None:
            self.poly_artist.remove()
            self.poly_artist = None
        if len(self.polygon_clicks) >= 2:
            self.poly_artist = MplPolygon(
                self.polygon_clicks,
                closed=len(self.polygon_clicks) == 4,
                fill=False,
                edgecolor="yellow",
                linewidth=2,
            )
            self.ax.add_patch(self.poly_artist)
        self.fig.canvas.draw_idle()
        self._update_title()
        self._update_save_path_label()

    def _update_title(self):
        n_saved = sum(len(v) for v in self.saved_slices.values())
        self.ax.set_title(
            f"[{self.condition}] {self.subject_id} {self.sequence} — "
            f"slice {self.current_slice}/{self.num_slices - 1} "
            f"({'sharpest' if self.current_slice == self.sharpest_slice else 'manual'}) | "
            f"letter {self.current_letter} | corners {len(self.polygon_clicks)}/4 | "
            f"erosion k={self.erosion_k} | saved entries {n_saved}",
            fontsize=10,
        )

    def on_click(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        if len(self.polygon_clicks) >= 4:
            self.polygon_clicks = []
        self.polygon_clicks.append((event.xdata, event.ydata))
        self._redraw()

    def on_key(self, event):
        if event.key == "right":
            self._go_slice(1)
        elif event.key == "left":
            self._go_slice(-1)
        elif event.key == "s":
            self._save_current_polygon()
        elif event.key == "c":
            self._clear_current_annotation()
        elif event.key == "n":
            self._go_volume(1)
        elif event.key == "p":
            self._go_volume(-1)
        else:
            return

    def on_letter_change(self, label: str):
        self._autosave_if_ready()
        self.current_letter = label
        self.polygon_clicks = []
        self._redraw()

    def run(self):
        self.file_list = self.scanner.scan()
        if not self.file_list:
            print(f"No files under {self.data_dir}")
            return
        print(f"Found {len(self.file_list)} volume(s).")
        print(
            "Click 4 corners (polygon). Keys: s=save, c=clear, ←/→ slice, n/p next/prev file; "
            "toolbar buttons mirror slice/volume navigation (autosave when 4 corners)."
        )

        self.fig = plt.figure(figsize=(13, 8))
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1.35, 0.65], wspace=0.06)
        self.ax = self.fig.add_subplot(gs[0, 0])
        ref_ax = self.fig.add_subplot(gs[0, 1])
        ref_path = reference_image_path()
        if ref_path:
            ref_ax.imshow(mpimg.imread(ref_path))
            ref_ax.set_title("Riferimento ROI A–E", fontsize=9)
        else:
            ref_ax.text(
                0.5,
                0.5,
                "Reference image\nnot found",
                ha="center",
                va="center",
                transform=ref_ax.transAxes,
                fontsize=9,
            )
        ref_ax.set_axis_off()
        plt.subplots_adjust(bottom=0.22)
        h0, w0 = 64, 64
        self.img_artist = self.ax.imshow(np.zeros((h0, w0)), cmap="gray")
        self.ax.set_axis_off()

        # Widgets must stay referenced or matplotlib garbage-collects their callbacks.
        ax_letter = plt.axes([0.05, 0.02, 0.12, 0.12])
        self.letter_radio = RadioButtons(ax_letter, tuple(SEGMENTATION_TYPES.keys()), active=0)

        self.letter_radio.on_clicked(self.on_letter_change)

        ax_k = plt.axes([0.18, 0.06, 0.22, 0.03])
        self.fig.text(0.29, 0.102, "Erosione", ha="center", va="bottom", fontsize=9)
        self.k_slider = Slider(ax_k, "", 0, 10, valinit=self.erosion_k, valstep=1)

        def on_k(val):
            self.erosion_k = int(val)
            self._redraw()

        self.k_slider.on_changed(on_k)

        ax_slice_prev = plt.axes([0.42, 0.04, 0.05, 0.06])
        self.slice_prev_button = Button(ax_slice_prev, "◀ slice")
        self.slice_prev_button.on_clicked(lambda _e: self._go_slice(-1))
        ax_slice_next = plt.axes([0.48, 0.04, 0.05, 0.06])
        self.slice_next_button = Button(ax_slice_next, "slice ▶")
        self.slice_next_button.on_clicked(lambda _e: self._go_slice(1))
        ax_vol_prev = plt.axes([0.54, 0.04, 0.05, 0.06])
        self.vol_prev_button = Button(ax_vol_prev, "◀ vol")
        self.vol_prev_button.on_clicked(lambda _e: self._go_volume(-1))
        ax_vol_next = plt.axes([0.60, 0.04, 0.05, 0.06])
        self.vol_next_button = Button(ax_vol_next, "vol ▶")
        self.vol_next_button.on_clicked(lambda _e: self._go_volume(1))

        ax_save = plt.axes([0.67, 0.04, 0.10, 0.06])
        self.save_button = Button(ax_save, "Save (s)")
        self.save_button.on_clicked(lambda _e: self._save_current_polygon())
        ax_clear = plt.axes([0.79, 0.04, 0.10, 0.06])
        self.clear_button = Button(ax_clear, "Clear (c)")
        self.clear_button.on_clicked(lambda _e: self._clear_current_annotation())

        self.save_path_text = self.fig.text(
            0.02,
            0.005,
            "",
            ha="left",
            va="bottom",
            fontsize=7,
            family="monospace",
            wrap=True,
        )

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.load_file(0)
        self._redraw()
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Annotate seed-sampling domains (4-click polygon).")
    parser.add_argument("--data-dir", default="Data", help="Root MRI data directory")
    parser.add_argument("--sampling-dir", default="Data_sampling", help="Annotation output root")
    parser.add_argument("--erosion-k", type=int, default=3, help="Binary erosion iterations for seed domain")
    args = parser.parse_args()
    SamplingDomainAnnotator(args.data_dir, args.sampling_dir, args.erosion_k).run()


if __name__ == "__main__":
    main()