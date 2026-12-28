"""Training loop: SGD, gradient accumulation, mixed precision, early stopping, resuming."""

from __future__ import annotations

import dataclasses
import gc
import logging
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from ..config import Config
from ..data.dataset import BratsData, make_loader
from ..losses import segmentation_loss
from ..models.network import build_model
from ..regions import REGIONS, fuse, region_probabilities, region_targets
from ..utils import amp_dtype, autocast, save_checkpoint, save_json, seed_everything
from .runs import Run

log = logging.getLogger("aremdunet")


class Trainer:
    def __init__(self, cfg: Config, data: BratsData, run: Run, device: torch.device, micro: int):
        self.cfg, self.run, self.device, self.micro = cfg, run, device, micro
        t = cfg.train
        seed_everything(t.seed + run.fold)
        fold, cuda = data.splits["folds"][run.fold], device.type == "cuda"
        self.train_loader = make_loader(data, fold["train"], cfg, True, micro, cuda)
        self.val_loader = make_loader(data, fold["val"], cfg, False, micro, cuda)
        self.net = build_model(run.model, cfg.model, cfg.runtime.checkpointing).to(device)
        self.opt = torch.optim.SGD(self.net.parameters(), t.lr, momentum=t.momentum,
                                   weight_decay=t.weight_decay, fused=cuda)
        self.dtype = amp_dtype(cfg.runtime, device)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.dtype == torch.float16)
        self.epoch, self.wait = 0, 0
        self.best_dice, self.best_loss = -1.0, math.inf
        self.history: list[dict] = []
        self.model_info = {
            "variant": run.model, "model": dataclasses.asdict(cfg.model),
            "norm_region": cfg.data.norm_region, "enhancing_label": data.enhancing_label,
            "patch_size": t.patch_size, "fingerprint": run.fingerprint,
        }

    # --- checkpoints ---------------------------------------------------------------------------

    def _save_meta(self, finished: bool) -> None:
        run = self.run
        save_json({
            "model": run.model, "fold": run.fold, "fingerprint": run.fingerprint,
            "split_id": run.split_id, "finished": finished, "epochs": self.epoch,
            "best_patch_dice": self.best_dice, "config": dataclasses.asdict(self.cfg),
        }, run.meta)

    def _save_last(self) -> None:
        save_checkpoint({
            "net": self.net.state_dict(), "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(), "epoch": self.epoch, "wait": self.wait,
            "best_dice": self.best_dice, "best_loss": self.best_loss, "history": self.history,
        }, self.run.last)

    def _resume(self) -> None:
        if not self.run.last.exists():
            return
        s = torch.load(self.run.last, map_location=self.device, weights_only=True)
        self.net.load_state_dict(s["net"])
        self.opt.load_state_dict(s["opt"])
        if s["scaler"]:  # empty when the earlier session did not use fp16
            self.scaler.load_state_dict(s["scaler"])
        self.epoch, self.wait, self.history = s["epoch"], s["wait"], s["history"]
        self.best_dice, self.best_loss = s["best_dice"], s["best_loss"]
        log.info("Resuming %s after epoch %d", self.run.folder.name, self.epoch)

    # --- one epoch -----------------------------------------------------------------------------

    def _to_device(self, x: torch.Tensor, y: torch.Tensor):
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

    def _train_epoch(self) -> float:
        t = self.cfg.train
        self.net.train()
        self.train_loader.sampler.epoch = self.epoch
        n_samples, n_batches = len(self.train_loader.dataset), len(self.train_loader)
        accumulate = t.effective_batch // self.micro
        total = torch.zeros((), device=self.device)
        for i, batch in enumerate(tqdm(self.train_loader, desc="train", leave=False)):
            x, y = self._to_device(*batch)
            # Weight by samples, so the last, smaller group is still a true mean.
            group = min(t.effective_batch, n_samples - i // accumulate * t.effective_batch)
            with autocast(self.device, self.dtype):
                logits = self.net(x)
            loss = segmentation_loss(logits, y) * len(x)
            self.scaler.scale(loss / group).backward()
            total += loss.detach()
            if (i + 1) % accumulate == 0 or i + 1 == n_batches:
                if not torch.isfinite(total):  # checked per update: a check per patch is slow
                    raise RuntimeError("The loss is not finite; lower train.lr.")
                self.scaler.unscale_(self.opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), t.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
        return total.item() / n_samples

    @torch.inference_mode()
    def _validate(self) -> tuple[float, list[float]]:
        self.net.eval()
        total = torch.zeros((), device=self.device)
        overlap = torch.zeros(3, device=self.device, dtype=torch.int64)
        size = torch.zeros_like(overlap)
        axes = (0, 2, 3, 4)
        for batch in tqdm(self.val_loader, desc="validate", leave=False):
            x, y = self._to_device(*batch)
            with autocast(self.device, self.dtype):
                logits = self.net(x)
            total += segmentation_loss(logits, y) * len(x)
            pred = fuse(region_probabilities(logits), self.cfg.infer.threshold)
            true = region_targets(y)
            overlap += (pred & true).sum(axes)
            size += pred.sum(axes) + true.sum(axes)
        dice = 2 * overlap / size.clamp(min=1)
        return total.item() / len(self.val_loader.dataset), dice.tolist()

    # --- whole run -----------------------------------------------------------------------------

    def fit(self) -> None:
        t = self.cfg.train
        self._save_meta(finished=False)
        self._resume()
        while self.epoch < t.max_epochs and self.wait < t.early_stop:
            lr = t.lr * (1 - self.epoch / t.max_epochs) ** t.poly_power
            for group in self.opt.param_groups:
                group["lr"] = lr
            train_loss = self._train_epoch()
            val_loss, dice = self._validate()
            self.epoch += 1
            self.history.append({
                "epoch": self.epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                **{f"val_{r}": d for r, d in zip(REGIONS, dice, strict=True)},
            })
            mean_dice = float(np.mean(dice))
            if mean_dice > self.best_dice:
                self.best_dice = mean_dice
                save_checkpoint({**self.model_info, "net": self.net.state_dict(),
                                 "epoch": self.epoch}, self.run.best)
            if val_loss < self.best_loss:
                self.best_loss, self.wait = val_loss, 0
            else:
                self.wait += 1
            pd.DataFrame(self.history).to_csv(self.run.history, index=False)
            self._save_last()
            log.info("%s epoch %d/%d | loss %.4f / %.4f | patch Dice WT %.3f CT %.3f EN %.3f",
                     self.run.folder.name, self.epoch, t.max_epochs, train_loss, val_loss, *dice)
        self._warn_if_stuck()
        self._save_meta(finished=True)
        self.run.last.unlink(missing_ok=True)

    def _warn_if_stuck(self) -> None:
        tail = pd.DataFrame(self.history).tail(10)
        stuck = [r for r in REGIONS if tail[f"val_{r}"].max() < 0.01]
        if stuck:
            log.warning("%s never learned %s. After a full-length run, retrain it with another "
                        "train.seed and a new train.output_dir.", self.run.folder.name, stuck)


def train_run(cfg: Config, data: BratsData, run: Run, device: torch.device) -> None:
    """Train, or resume, one run. Falls back to smaller micro batches if memory runs out."""
    run.check()
    if run.finished:
        log.info("%s is already trained", run.folder.name)
        return
    micro = cfg.train.micro_batch
    while True:
        try:
            Trainer(cfg, data, run, device, micro).fit()
            return
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise RuntimeError("One patch does not fit in GPU memory; set "
                                   "runtime.checkpointing=true.") from None
        # Outside "except", so the failed attempt can really be freed.
        micro //= 2
        gc.collect()
        torch.cuda.empty_cache()
        log.warning("Out of GPU memory: continuing with micro_batch=%d "
                    "(the effective batch is unchanged)", micro)
