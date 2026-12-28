"""Loss = (Loss_WT + Loss_CT + Loss_EN) / 3, each being soft Dice + cross-entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .regions import region_targets


def soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    p, t = prob.flatten(1), target.float().flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def segmentation_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = logits.float()  # half precision overflows when a whole patch is summed
    if logits.dim() == 6:
        t = region_targets(y)
        return torch.stack([
            soft_dice_loss(logits[:, r].softmax(1)[:, 1], t[:, r])
            + F.cross_entropy(logits[:, r], t[:, r].long())
            for r in range(3)
        ]).mean()
    p = logits.softmax(1)
    dice = torch.stack([soft_dice_loss(p[:, c], y == c) for c in (1, 2, 3)]).mean()
    return dice + F.cross_entropy(logits, y)
