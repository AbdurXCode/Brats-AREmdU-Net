"""Sliding-window prediction, evaluation and export of whole scans."""

from __future__ import annotations

import logging
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..config import Config, ModelConfig
from ..data.cases import scan
from ..data.dataset import BratsData
from ..data.preprocessing import preprocess
from ..metrics import region_scores
from ..models.network import SegNet, build_model
from ..regions import fuse, region_probabilities, region_targets
from ..utils import amp_dtype, autocast, load_json, save_json
from .runs import Run

log = logging.getLogger("aremdunet")


def load_model(path: Path, device: torch.device) -> tuple[SegNet, dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} does not exist; train this model first.")
    state = torch.load(path, map_location=device, weights_only=True)
    net = build_model(state["variant"], ModelConfig(**state["model"])).to(device)
    net.load_state_dict(state.pop("net"))
    return net.eval(), state


@torch.inference_mode()
def predict_volume(net: SegNet, image: np.ndarray, cfg: Config, device: torch.device,
                   patch: int) -> torch.Tensor:
    """Region probabilities (3, H, W, D) on ``device``, averaged over overlapping windows."""
    dtype = amp_dtype(cfg.runtime, device)
    x = torch.from_numpy(np.array(image, dtype=np.float32)).to(device)
    shape = x.shape[1:]
    pad = [max(patch - n, 0) for n in shape]
    if any(pad):
        x = torch.stack([F.pad(c[None], (0, pad[2], 0, pad[1], 0, pad[0]), value=c.min().item())[0]
                         for c in x])
    step = max(1, int(patch * (1 - cfg.infer.overlap)))
    starts = [sorted({*range(0, n - patch, step), n - patch}) for n in x.shape[1:]]
    windows = [tuple(slice(s, s + patch) for s in corner) for corner in product(*starts)]
    total = torch.zeros((3, *x.shape[1:]), device=device)
    count = torch.zeros(x.shape[1:], device=device)
    for i in range(0, len(windows), cfg.infer.window_batch):
        chunk = windows[i : i + cfg.infer.window_batch]
        with autocast(device, dtype):
            logits = net(torch.stack([x[(slice(None), *w)] for w in chunk]))
        for w, prob in zip(chunk, region_probabilities(logits), strict=True):
            total[(slice(None), *w)] += prob
            count[w] += 1
    return (total / count)[:, : shape[0], : shape[1], : shape[2]]


def evaluate_run(cfg: Config, data: BratsData, run: Run, split: str,
                 device: torch.device) -> pd.DataFrame:
    """Whole-volume scores on the run's validation fold ("cv") or on the held-out patients."""
    run.check()
    if not run.finished:
        raise RuntimeError(f"{run.folder.name} has not finished training.")
    csv, meta = run.scores(split), run.scores(split).with_suffix(".json")
    # window_batch only affects speed
    key = {"overlap": cfg.infer.overlap, "threshold": cfg.infer.threshold}
    if csv.exists() and meta.exists() and load_json(meta) == key:
        return pd.read_csv(csv)
    ids = data.splits["holdout"] if split == "holdout" else data.splits["folds"][run.fold]["val"]
    net, info = load_model(run.best, device)
    rows = []
    for cid in tqdm(ids, desc=f"evaluate {run.folder.name} ({split})"):
        x, y = data.load(cid)
        prob = predict_volume(net, x, cfg, device, info["patch_size"])
        true = region_targets(torch.from_numpy(np.array(y))[None].to(device))[0]
        rows.append({"case": cid, "model": run.model, "fold": run.fold,
                     **region_scores(fuse(prob, cfg.infer.threshold), true)})
    table = pd.DataFrame(rows)
    table.to_csv(csv, index=False)
    save_json(key, meta)
    return table


def predict_folder(cfg: Config, checkpoints: list[Path], source: Path, dest: Path,
                   device: torch.device) -> None:
    """Segment every scan in ``source``; several checkpoints are averaged."""
    cases = scan(source)
    if not cases:
        raise FileNotFoundError(f"No case with all four modalities was found in {source}.")
    models = [load_model(c, device) for c in checkpoints]
    first = models[0][1]
    for name in ("norm_region", "enhancing_label", "patch_size"):
        if any(info[name] != first[name] for _, info in models):
            raise ValueError(f"The checkpoints were trained with different {name} values.")
    dest.mkdir(parents=True, exist_ok=True)
    for cid, files in tqdm(cases.items(), desc="predict"):
        images = {k: v for k, v in files.items() if k != "seg"}
        case = preprocess(images, first["enhancing_label"], first["norm_region"])
        prob = sum(predict_volume(net, case.image, cfg, device, first["patch_size"])
                   for net, _ in models) / len(models)
        wt, ct, en = fuse(prob, cfg.infer.threshold).cpu().numpy()
        labels = np.zeros(wt.shape, np.uint8)
        labels[wt], labels[ct] = 2, 1
        labels[en] = first["enhancing_label"]
        full = np.zeros(case.shape, np.uint8)
        full[case.box] = labels
        nib.save(nib.Nifti1Image(full, case.affine), dest / f"{cid}.nii.gz")
    log.info("Saved %d segmentations to %s", len(cases), dest)
