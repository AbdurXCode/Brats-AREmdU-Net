"""Collects every finished run into tables and figures."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch

from ..config import Config
from ..data.dataset import BratsData
from ..engine.inference import evaluate_run
from ..engine.runs import open_run
from ..models.network import MAIN_MODEL, VARIANTS
from . import figures, tables

log = logging.getLogger("aremdunet")


def build_report(cfg: Config, data: BratsData, device: torch.device) -> Path:
    dest = Path(cfg.train.output_dir) / "report"
    runs = [open_run(cfg, data, m, k) for m in VARIANTS for k in range(cfg.data.folds)]
    runs = [r for r in runs if r.finished]
    if not runs:
        raise RuntimeError("No finished run was found; run 'train' first.")
    cv = pd.concat([evaluate_run(cfg, data, r, "cv", device) for r in runs], ignore_index=True)
    ablation = tables.ablation_table(cv)
    tables.save_table(ablation, dest / "table3_ablation.csv")
    figures.ablation_chart(ablation, dest / "ablation.png")

    main_runs = [r for r in runs if r.model == MAIN_MODEL]
    if main_runs:
        tables.save_table(tables.cross_validation_table(cv), dest / "table5_cross_validation.csv")
        figures.training_curves(main_runs, dest / "training_curves.png")
    if main_runs and main_runs[0].fold == 0:
        holdout = evaluate_run(cfg, data, main_runs[0], "holdout", device)
        tables.save_table(tables.holdout_table(holdout), dest / "holdout_metrics.csv")
        for name, reference in (("table4", "BraTS2018"), ("table6", "BraTS2021")):
            table = tables.comparison_table(holdout, reference, cfg.data.name)
            tables.save_table(table, dest / f"{name}_{reference}.csv", index=False)
        figures.example_figure(cfg, data, main_runs[0], holdout, device, dest / "examples.png")
    log.info("Report saved to %s", dest)
    return dest
