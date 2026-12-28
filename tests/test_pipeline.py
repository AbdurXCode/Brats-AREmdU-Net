"""Whole workflow on synthetic scans."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from aremdunet.cli import main
from aremdunet.config import load_config
from aremdunet.data.dataset import BratsData
from aremdunet.engine import trainer
from aremdunet.engine.runs import open_run

DEVICE = torch.device("cpu")


def test_all_commands(raw_data, overrides, tmp_path):
    common = ["--config", "configs/quick.yaml", "--set", *overrides]
    main(["prepare", *common])
    main(["all", "--models", "U-Net", "AREmdU-Net", "--folds", "0", *common])
    report = tmp_path / "out" / "report"
    assert {p.name for p in report.iterdir()} == {
        "table3_ablation.csv", "table4_BraTS2018.csv", "table5_cross_validation.csv",
        "table6_BraTS2021.csv", "holdout_metrics.csv", "ablation.png", "training_curves.png",
        "examples.png"}
    best = tmp_path / "out" / "runs" / "AREmdU-Net_fold0" / "best.pt"
    main(["predict", "--input", str(raw_data / "BraTS-GLI-00099-000"), "--output",
          str(tmp_path / "masks"), "--checkpoints", str(best), str(best), *common])
    mask = nib.load(tmp_path / "masks" / "BraTS-GLI-00099-000.nii.gz")
    assert mask.shape == (72, 76, 60)
    assert set(np.unique(np.asarray(mask.dataobj))) <= {0, 1, 2, 3}


def test_interrupted_run_equals_uninterrupted_run(cfg, tmp_path, monkeypatch):
    data, histories = BratsData(cfg), []
    for name, interrupt in (("a", False), ("b", True)):
        cfg.train.output_dir = str(tmp_path / name)
        run = open_run(cfg, data, "AREmdU-Net", 0)
        if interrupt:
            validate, calls = trainer.Trainer._validate, []

            def fail_second(self, validate=validate, calls=calls):
                calls.append(1)
                if len(calls) == 2:
                    raise KeyboardInterrupt
                return validate(self)

            monkeypatch.setattr(trainer.Trainer, "_validate", fail_second)
            with pytest.raises(KeyboardInterrupt):
                trainer.train_run(cfg, data, run, DEVICE)
            assert run.last.exists() and not run.finished
        trainer.train_run(cfg, data, run, DEVICE)
        assert run.finished and not run.last.exists()
        histories.append(pd.read_csv(run.history))
    pd.testing.assert_frame_equal(*histories)


def test_runs_are_protected(cfg, overrides):
    cfg.train.max_epochs = 1
    data = BratsData(cfg)
    run = open_run(cfg, data, "U-Net", 0)
    trainer.train_run(cfg, data, run, DEVICE)

    def reopen(*changes):
        other = load_config(None, [*overrides, "train.max_epochs=1", *changes])
        return open_run(other, BratsData(other), "U-Net", 0)

    reopen("train.micro_batch=2", "runtime.checkpointing=true").check()  # speed and memory only
    for change in ("data.split_seed=1", "train.seed=1", "train.lr=0.1"):
        with pytest.raises(RuntimeError, match="different settings"):
            reopen(change).check()
    assert run.best.exists()
    assert reopen("train.seed=1").split_id == run.split_id  # the seed never moves patients


def test_out_of_memory_halves_the_micro_batch(cfg, monkeypatch):
    tried = []

    class Fake:
        def __init__(self, _cfg, _data, _run, _device, micro):
            tried.append(micro)

        def fit(self):
            if tried[-1] > 1:
                raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(trainer, "Trainer", Fake)
    cfg.train.effective_batch = cfg.train.micro_batch = 4
    data = BratsData(cfg)
    trainer.train_run(cfg, data, open_run(cfg, data, "U-Net", 0), DEVICE)
    assert tried == [4, 2, 1]
