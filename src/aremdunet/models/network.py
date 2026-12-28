"""AREmdU-Net and the three smaller models of the ablation study (table 3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .blocks import DecoderBlock, EncoderBlock, conv_block


@dataclass(frozen=True)
class Variant:
    depth: int  # number of downsamplings
    multipath: bool
    attention: bool
    residual: bool


VARIANTS = {
    "U-Net": Variant(4, multipath=False, attention=False, residual=False),
    "AmdU-Net": Variant(4, multipath=True, attention=True, residual=False),
    "ARmdU-Net": Variant(4, multipath=True, attention=True, residual=True),
    "AREmdU-Net": Variant(5, multipath=True, attention=True, residual=True),
}
MAIN_MODEL = "AREmdU-Net"


class DecoderPath(nn.Module):
    """Base block, decoder blocks and output block of one path."""

    def __init__(self, features: list[int], att_filters: int | None, n_out: int, slope: float):
        super().__init__()
        c = features[-1] // 2
        self.base = conv_block(features[-1], c, slope)
        blocks = []
        for cskip in reversed(features[:-1]):
            cout = (cskip + 1) // 2  # 200, 100, 50, 25, 13
            blocks.append(DecoderBlock(c, cskip, cout, att_filters, slope))
            c = cout
        self.blocks = nn.ModuleList(blocks)
        # Softmax is applied in the loss and at inference, which is numerically safer.
        self.out = nn.Sequential(
            nn.Conv3d(c, c, 1), nn.BatchNorm3d(c), nn.LeakyReLU(slope), nn.Conv3d(c, n_out, 1)
        )


class SegNet(nn.Module):
    """Logits: (B, 3, 2, H, W, D) for three paths, (B, 4, H, W, D) for the U-Net baseline."""

    def __init__(self, variant: Variant, cfg: ModelConfig, checkpointing: bool = False):
        super().__init__()
        self.multipath, self.checkpointing = variant.multipath, checkpointing
        f, slope = list(cfg.features[: variant.depth + 1]), cfg.leaky_slope
        channels = [4, *f]  # four MRI modalities
        self.enc = nn.ModuleList(
            EncoderBlock(channels[i], channels[i + 1], down=i > 0, residual=variant.residual,
                         n_conv=1 if i == 5 else 2, slope=slope)  # table 2: block 5 has one conv
            for i in range(len(f))
        )
        att = cfg.attention_filters if variant.attention else None
        n_paths, n_out = (3, 2) if variant.multipath else (1, 4)
        self.paths = nn.ModuleList(DecoderPath(f, att, n_out, slope) for _ in range(n_paths))

    def _run(self, block: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and self.training:
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.enc:
            x = self._run(block, x)
            skips.append(x)
        outs = []
        for path in self.paths:
            d = path.base(skips[-1])
            for block, skip in zip(path.blocks, reversed(skips[:-1]), strict=True):
                d = self._run(block, d, skip)
            outs.append(path.out(d))
        return torch.stack(outs, 1) if self.multipath else outs[0]


def build_model(name: str, cfg: ModelConfig, checkpointing: bool = False) -> SegNet:
    return SegNet(VARIANTS[name], cfg, checkpointing)
