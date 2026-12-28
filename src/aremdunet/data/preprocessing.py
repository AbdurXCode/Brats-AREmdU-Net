"""Normalization (equation 2) and cropping to the brain bounding box."""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np

from .cases import MODALITIES, Files


@dataclass
class Case:
    image: np.ndarray  # (4, H, W, D), normalized and cropped
    label: np.ndarray | None  # 0 background, 1 core, 2 edema, 3 enhancing
    box: tuple[slice, slice, slice]
    affine: np.ndarray
    shape: tuple[int, int, int]  # before cropping


def bounding_box(mask: np.ndarray) -> tuple[slice, slice, slice]:
    box = []
    for axis in range(3):
        used = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        if not len(used):
            raise ValueError("The scan is empty.")
        box.append(slice(int(used[0]), int(used[-1]) + 1))
    return tuple(box)


def preprocess(files: Files, enhancing_label: int, norm_region: str) -> Case:
    images = [nib.load(files[m]) for m in MODALITIES]
    x = np.stack([np.asarray(i.dataobj, dtype=np.float32) for i in images])
    brain = (x != 0).any(0)
    box = bounding_box(brain)
    for i in range(len(x)):
        values = x[i][brain] if norm_region == "brain" else x[i]
        x[i] = (x[i] - values.mean()) / (values.std() + 1e-8)
    y = None
    if "seg" in files:
        seg = np.asarray(nib.load(files["seg"]).dataobj).round().astype(np.uint8)
        if enhancing_label == 4 and (seg == 3).any():
            raise ValueError(f"{files['seg']} contains label 3, but data.enhancing_label is 4.")
        y = np.zeros_like(seg)
        for source, target in ((1, 1), (2, 2), (enhancing_label, 3)):
            y[seg == source] = target
        y = y[box]
    return Case(x[(slice(None), *box)], y, box, images[0].affine, brain.shape)
