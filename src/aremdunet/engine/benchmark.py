"""Measures real training steps, to choose settings before a long run."""

from __future__ import annotations

import logging
import time

import torch

from ..config import Config
from ..losses import segmentation_loss
from ..models.network import build_model
from ..utils import amp_dtype, autocast

log = logging.getLogger("aremdunet")


def benchmark(cfg: Config, model: str, device: torch.device, steps: int = 12) -> dict | None:
    """Seconds per patch and peak memory, or None if ``train.micro_batch`` does not fit."""
    t, dtype = cfg.train, amp_dtype(cfg.runtime, device)
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    times = []
    try:
        net = build_model(model, cfg.model, cfg.runtime.checkpointing).to(device).train()
        opt = torch.optim.SGD(net.parameters(), 1e-4, momentum=t.momentum, fused=cuda)
        x = torch.randn(t.micro_batch, 4, *[t.patch_size] * 3, device=device)
        y = torch.randint(0, 4, (t.micro_batch, *[t.patch_size] * 3), device=device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for _ in range(steps):
            start = time.perf_counter()
            with autocast(device, dtype):
                logits = net(x)
            scaler.scale(segmentation_loss(logits, y)).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    except torch.cuda.OutOfMemoryError:
        return None
    seconds = sorted(times[steps // 3 :])
    return {
        "seconds_per_patch": seconds[len(seconds) // 2] / t.micro_batch,
        "peak_gb": torch.cuda.max_memory_reserved() / 1e9 if cuda else float("nan"),
    }
