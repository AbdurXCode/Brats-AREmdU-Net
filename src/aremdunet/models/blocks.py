"""Building blocks of AREmdU-Net (figures 7 to 10 and table 2 of the paper)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def conv_block(cin: int, cout: int, slope: float, stride: int = 1) -> nn.Sequential:
    """3x3x3 convolution + instance norm + LeakyReLU.

    Padding is 1: with the paper's p=0 the sizes in table 2 are impossible.
    """
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, stride, padding=1),
        nn.InstanceNorm3d(cout, affine=True),
        nn.LeakyReLU(slope, inplace=True),
    )


class EncoderBlock(nn.Module):
    """Optional strided conv, then convolutions with an optional residual shortcut."""

    def __init__(self, cin: int, cout: int, down: bool, residual: bool, n_conv: int, slope: float):
        super().__init__()
        self.down = conv_block(cin, cout, slope, stride=2) if down else nn.Identity()
        width = cout if down else cin
        layers: list[nn.Module] = []
        c = width
        for _ in range(n_conv - 1):
            layers.append(conv_block(c, cout, slope))
            c = cout
        layers += [nn.Conv3d(c, cout, 3, padding=1), nn.InstanceNorm3d(cout, affine=True)]
        self.f = nn.Sequential(*layers)
        self.short = nn.Sequential(nn.ReLU(), nn.Conv3d(width, cout, 1)) if residual else None
        self.act = nn.LeakyReLU(slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        y = self.f(x)
        if self.short is not None:
            y = y + self.short(x)
        return self.act(y)


class AttentionGate(nn.Module):
    """Equation 1: x * alpha. ``x`` is the encoder skip, ``g`` the coarser decoder feature."""

    def __init__(self, cx: int, cg: int, filters: int):
        super().__init__()
        self.wx = nn.Conv3d(cx, filters, 1, stride=2)
        self.wg = nn.Conv3d(cg, filters, 1)
        self.psi = nn.Conv3d(filters, 1, 1)

    def coefficients(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g))))
        return F.interpolate(a, size=x.shape[2:], mode="trilinear", align_corners=False)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x * self.coefficients(x, g)


class DecoderBlock(nn.Module):
    """Transposed conv, attention-gated skip, double conv."""

    def __init__(self, cin: int, cskip: int, cout: int, att_filters: int | None, slope: float):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, 2)
        self.ag = AttentionGate(cskip, cin, att_filters) if att_filters else None
        self.conv = nn.Sequential(
            conv_block(cout + cskip, cout, slope), conv_block(cout, cout, slope)
        )

    def forward(self, d: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if self.ag is not None:
            skip = self.ag(skip, d)
        return self.conv(torch.cat([self.up(d), skip], 1))
