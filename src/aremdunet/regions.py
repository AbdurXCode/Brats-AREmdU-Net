"""Tumor regions: WT (whole), CT (core), EN (enhancing), with EN inside CT inside WT."""

from __future__ import annotations

import torch

REGIONS = ("WT", "CT", "EN")


def region_targets(y: torch.Tensor) -> torch.Tensor:
    """Class map (B, H, W, D) of 0 background, 1 core, 2 edema, 3 enhancing to (B, 3, H, W, D)."""
    return torch.stack([y > 0, (y == 1) | (y == 3), y == 3], 1)


def region_probabilities(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    if logits.dim() == 6:
        return logits.softmax(2)[:, :, 1]
    p = logits.softmax(1)
    return torch.stack([1 - p[:, 0], p[:, 1] + p[:, 3], p[:, 3]], 1)


def fuse(prob: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Threshold each region, then impose the hierarchy (section 3.1.4)."""
    wt, ct, en = (prob > threshold).unbind(-4)
    ct = ct & wt
    return torch.stack([wt, ct, en & ct], -4)
