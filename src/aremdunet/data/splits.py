"""Patient-level splits: scans of one patient never land on both sides."""

from __future__ import annotations

import random

from ..config import DataConfig
from .cases import patient_of


def make_splits(case_ids, cfg: DataConfig) -> dict:
    """Returns ``{"holdout": ids, "folds": [{"train": ids, "val": ids}, ...]}``."""
    ids = sorted(case_ids)
    patients = sorted({patient_of(i) for i in ids})
    random.Random(cfg.split_seed).shuffle(patients)
    if cfg.max_patients:
        patients = patients[: cfg.max_patients]
    n_holdout = max(1, round(len(patients) * cfg.holdout_frac))
    holdout, dev = set(patients[:n_holdout]), patients[n_holdout:]
    if len(dev) < cfg.folds:
        raise ValueError(f"Only {len(dev)} development patients for {cfg.folds} folds.")

    def pick(group: set[str]) -> list[str]:
        return [i for i in ids if patient_of(i) in group]

    folds = []
    for k in range(cfg.folds):
        val = set(dev[k :: cfg.folds])
        folds.append({"train": pick(set(dev) - val), "val": pick(val)})
    return {"holdout": pick(holdout), "folds": folds}
