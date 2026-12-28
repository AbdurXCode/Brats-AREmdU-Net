"""Cached cases, random patches and data loaders."""

from __future__ import annotations

import logging
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchio as tio
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from ..config import Config
from ..utils import digest, load_json, save_array, save_json
from .cases import detect_enhancing_label, extract_archives, scan, select_cases
from .preprocessing import preprocess
from .splits import make_splits

log = logging.getLogger("aremdunet")
MIN_FREE_BYTES = 10e9  # the cache never fills the disk beyond this


class BratsData:
    """The dataset: which cases exist, how they are split, and how to load one."""

    def __init__(self, cfg: Config):
        d = cfg.data
        cases = scan(d.root)
        if not cases and Path(d.root).is_dir() and extract_archives(d.root):
            cases = scan(d.root)
        self.labelled, self.unlabelled = select_cases(cases, d.cohorts, d.pre_treatment_only)
        self.norm_region = d.norm_region
        self.enhancing_label = self._enhancing_label(d.enhancing_label, Path(d.cache_dir))
        source = [str(Path(d.root).resolve()), d.norm_region, self.enhancing_label]
        self.cache = Path(d.cache_dir) / digest(source)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.splits = make_splits(self.labelled, d)

    def _enhancing_label(self, setting, cache_dir: Path) -> int:
        if setting != "auto":
            return setting
        path = cache_dir / f"labels_{digest(sorted(f['seg'] for f in self.labelled.values()))}.json"
        if not path.exists():
            save_json(detect_enhancing_label(self.labelled), path)
        label = load_json(path)
        log.info("Enhancing tumor label: %d", label)
        return label

    def used_cases(self) -> list[str]:
        fold = self.splits["folds"][0]
        return sorted({*self.splits["holdout"], *fold["train"], *fold["val"]})

    def load(self, cid: str) -> tuple[np.ndarray, np.ndarray]:
        """Memory-mapped when cached, so reading a patch does not read the whole scan."""
        fx, fy = self.cache / f"{cid}_x.npy", self.cache / f"{cid}_y.npy"
        if fy.exists():  # written last, so its presence means that both files are complete
            return np.load(fx, mmap_mode="r"), np.load(fy, mmap_mode="r")
        case = preprocess(self.labelled[cid], self.enhancing_label, self.norm_region)
        x = case.image.astype(np.float16)
        if shutil.disk_usage(self.cache).free > MIN_FREE_BYTES:
            save_array(x, fx)
            save_array(case.label, fy)
        return x, case.label

    def _warm(self, cid: str) -> None:
        self.load(cid)

    def build_cache(self, workers: int) -> None:
        todo = [c for c in self.used_cases() if not (self.cache / f"{c}_y.npy").exists()]
        if not todo:
            log.info("Cache is complete")
            return
        with ProcessPoolExecutor(max(1, workers)) as pool:
            for _ in tqdm(pool.map(self._warm, todo), total=len(todo), desc="preprocessing"):
                pass


def crop_patch(x: np.ndarray, y: np.ndarray, size: int, corner: list[int] | None = None):
    """A ``size``-cube at ``corner`` (random if None), padded where the scan is smaller."""
    if corner is None:
        corner = [int(torch.randint(0, max(n - size, 0) + 1, (1,))) for n in y.shape]
    window = tuple(slice(c, c + size) for c in corner)
    px = np.array(x[(slice(None), *window)], dtype=np.float32)
    py = np.array(y[window])
    pads = [(0, size - n) for n in py.shape]
    if any(after for _, after in pads):
        px = np.stack([np.pad(c, pads, constant_values=float(c.min())) for c in px])
        py = np.pad(py, pads)
    return px, py


class PatchDataset(Dataset):
    """Indexed by ``(item, seed)``: the seed fixes the patch and its augmentation."""

    def __init__(self, data: BratsData, ids: list[str], cfg: Config, augment: bool):
        self.data, self.size = data, cfg.train.patch_size
        self.items = [i for i in ids for _ in range(cfg.train.patches_per_case)]
        self.aug_prob = cfg.train.aug_prob if augment else 0.0
        self.augment = tio.Compose([
            tio.RandomFlip(axes=(0, 1, 2), flip_probability=0.5),
            tio.RandomAffine(scales=0.1, degrees=15, translation=0),
            tio.RandomGamma(log_gamma=0.3),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        index, seed = key
        x, y = self.data.load(self.items[index])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            px, py = crop_patch(x, y, self.size)
            image, label = torch.from_numpy(px), torch.from_numpy(py)
            if torch.rand(1).item() < self.aug_prob:
                subject = self.augment(tio.Subject(
                    image=tio.ScalarImage(tensor=image), label=tio.LabelMap(tensor=label[None])
                ))
                image, label = subject["image"].data.float(), subject["label"].data[0]
        return image.contiguous(), label.long().contiguous()


class SeededSampler(Sampler):
    """Yields ``(item, seed)``. An epoch is identical however often training was interrupted."""

    def __init__(self, length: int, seed: int, shuffle: bool):
        self.length, self.seed, self.shuffle, self.epoch = length, seed, shuffle, 0

    def __len__(self) -> int:
        return self.length

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        order = torch.randperm(self.length, generator=g) if self.shuffle \
            else torch.arange(self.length)
        seeds = torch.randint(0, 2**62, (self.length,), generator=g)
        return iter(list(zip(order.tolist(), seeds.tolist(), strict=True)))


def make_loader(data: BratsData, ids: list[str], cfg: Config, train: bool, micro_batch: int,
                pin_memory: bool) -> DataLoader:
    dataset = PatchDataset(data, ids, cfg, augment=train)
    workers = cfg.runtime.num_workers if train else (cfg.runtime.num_workers + 1) // 2
    return DataLoader(
        dataset, batch_size=micro_batch,
        sampler=SeededSampler(len(dataset), cfg.train.seed, shuffle=train),
        num_workers=workers, pin_memory=pin_memory, persistent_workers=workers > 0,
    )
