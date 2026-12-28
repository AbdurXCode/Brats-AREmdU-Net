"""Small helpers shared by the whole package."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import torch

from .config import RuntimeConfig

log = logging.getLogger("aremdunet")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def setup_device(cfg: RuntimeConfig) -> torch.device:
    if not torch.cuda.is_available():
        log.warning("No CUDA GPU is visible to PyTorch; running on the CPU will be very slow.")
        return torch.device("cpu")
    torch.backends.cudnn.benchmark = True  # the patch size never changes
    torch.cuda.set_per_process_memory_fraction(cfg.gpu_memory_fraction)
    return torch.device("cuda")


def amp_dtype(cfg: RuntimeConfig, device: torch.device) -> torch.dtype | None:
    """Mixed-precision type, or None for full precision."""
    if device.type != "cuda" or cfg.amp in ("off", False):  # YAML reads a bare off as False
        return None
    if cfg.amp == "auto":
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return torch.bfloat16 if native_bf16 else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[cfg.amp]


def autocast(device: torch.device, dtype: torch.dtype | None) -> AbstractContextManager:
    return torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _atomic_write(path: Path, write) -> None:
    """Write to a temporary file, then rename: an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    tmp.replace(path)


def save_checkpoint(state: dict, path: Path) -> None:
    _atomic_write(path, lambda tmp: torch.save(state, tmp))


def save_json(obj, path: Path) -> None:
    _atomic_write(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_array(arr: np.ndarray, path: Path) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.save(f, arr)

    _atomic_write(path, write)
