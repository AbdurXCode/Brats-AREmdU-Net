"""Whole-volume scores."""

from __future__ import annotations

import math

import torch

from .regions import REGIONS


def region_scores(pred: torch.Tensor, true: torch.Tensor) -> dict[str, float]:
    """Dice, sensitivity and positive predictive value of boolean (3, H, W, D) masks.

    Dice is 1 when a region is absent from both masks (the BraTS convention).
    """
    scores = {}
    for p, t, name in zip(pred, true, REGIONS, strict=True):
        tp, n_pred, n_true = int((p & t).sum()), int(p.sum()), int(t.sum())
        scores[f"Dice_{name}"] = 2 * tp / (n_pred + n_true) if n_pred + n_true else 1.0
        scores[f"Sens_{name}"] = tp / n_true if n_true else math.nan
        scores[f"PPV_{name}"] = tp / n_pred if n_pred else math.nan
    return scores
