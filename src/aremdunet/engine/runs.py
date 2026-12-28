"""One run = one model trained on one fold. Guards against mixing incompatible results."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..data.dataset import BratsData
from ..utils import digest, load_json


@dataclass
class Run:
    folder: Path
    model: str
    fold: int
    split_id: str
    fingerprint: str

    @property
    def best(self) -> Path:
        return self.folder / "best.pt"

    @property
    def last(self) -> Path:
        return self.folder / "last.pt"

    @property
    def meta(self) -> Path:
        return self.folder / "run.json"

    @property
    def history(self) -> Path:
        return self.folder / "history.csv"

    def scores(self, split: str) -> Path:
        return self.folder / f"scores_{split}.csv"

    @property
    def finished(self) -> bool:
        return self.meta.exists() and load_json(self.meta)["finished"]

    def check(self) -> None:
        """Refuse to touch a run that was made with other settings or another patient split."""
        if self.meta.exists() and load_json(self.meta)["fingerprint"] != self.fingerprint:
            raise RuntimeError(
                f"{self.folder} was trained with different settings or a different patient split. "
                "Restore those settings, choose another train.output_dir, or pass --overwrite to "
                "'train' to delete this run and start again."
            )

    def delete(self) -> None:
        names = ("best.pt", "last.pt", "run.json", "history.csv")
        for path in [*(self.folder / n for n in names), *self.folder.glob("scores_*")]:
            path.unlink(missing_ok=True)


def open_run(cfg: Config, data: BratsData, model: str, fold: int) -> Run:
    split_id = digest(data.splits)
    # micro_batch and everything in "runtime" only change speed and memory, so a run can be
    # resumed after changing them. Any other training setting, and the split, must be the same.
    train = dataclasses.asdict(cfg.train)
    del train["micro_batch"], train["output_dir"]
    fingerprint = digest({
        "split": split_id, "norm": cfg.data.norm_region, "enhancing": data.enhancing_label,
        "model": dataclasses.asdict(cfg.model), "train": train, "variant": model, "fold": fold,
    })
    folder = Path(cfg.train.output_dir) / "runs" / f"{model}_fold{fold}"
    return Run(folder, model, fold, split_id, fingerprint)
