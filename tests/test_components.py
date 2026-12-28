import math

import numpy as np
import pytest
import torch

from aremdunet.config import DataConfig, load_config
from aremdunet.data.cases import patient_of, scan, select_cases
from aremdunet.data.dataset import BratsData, PatchDataset, crop_patch
from aremdunet.data.preprocessing import preprocess
from aremdunet.data.splits import make_splits
from aremdunet.losses import segmentation_loss
from aremdunet.metrics import region_scores
from aremdunet.regions import fuse, region_targets


def test_config_files_and_errors():
    assert load_config("configs/paper.yaml") == load_config()  # defaults are the paper settings
    assert load_config("configs/quick.yaml", ["train.weight_decay=1e-6"]).train.weight_decay == 1e-6
    for bad in ("train.typo=1", "nope.lr=1", "train.micro_batch=3", "train.lr"):
        with pytest.raises(ValueError):
            load_config(None, [bad])


def test_scores():
    true = torch.zeros(3, 4, 4, 4, dtype=torch.bool)
    true[:2, :2] = True  # EN is absent
    pred = true.clone()
    pred[:, 1] = False
    s = region_scores(pred, true)
    assert s["Dice_WT"] == pytest.approx(2 / 3)
    assert s["Sens_WT"] == 0.5 and s["PPV_WT"] == 1 and s["Dice_EN"] == 1
    assert math.isnan(s["Sens_EN"])


def test_fusion_is_nested_and_perfect_logits_have_no_loss():
    wt, ct, en = fuse(torch.rand(2, 3, 8, 8, 8)).unbind(1)
    assert (en <= ct).all() and (ct <= wt).all()
    y = torch.randint(0, 4, (2, 8, 8, 8))
    t = region_targets(y).float() * 40 - 20
    assert segmentation_loss(torch.stack([-t, t], 2), y) < 1e-3


def test_splits_keep_patients_apart():
    ids = [f"BraTS-GLI-{p:05d}-{t:03d}" for p in range(100) for t in range(1 + p % 3)]
    splits = make_splits(ids, DataConfig())
    holdout = {patient_of(i) for i in splits["holdout"]}
    validated = []
    for fold in splits["folds"]:
        train, val = ({patient_of(i) for i in fold[k]} for k in ("train", "val"))
        assert not (train & val or train & holdout or val & holdout)
        validated += fold["val"]
    assert sorted(validated + splits["holdout"]) == ids


def test_selection_and_labels(raw_data):
    cases = scan(raw_data)
    labelled, unlabelled = select_cases(cases, ["GLI"], True)
    assert len(labelled) == 8 and list(unlabelled) == ["BraTS-GLI-00099-000"]
    case = preprocess(next(iter(labelled.values())), 3, "image")
    assert set(np.unique(case.label)) == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="label 3"):
        preprocess(next(iter(labelled.values())), 4, "image")


def test_patches(cfg):
    x = np.random.rand(4, 70, 70, 40).astype(np.float16)
    px, py = crop_patch(x, np.ones((70, 70, 40), np.uint8), 64)
    assert px.shape == (4, 64, 64, 64) and py[..., 40:].sum() == 0
    data = BratsData(cfg)
    dataset = PatchDataset(data, data.used_cases(), cfg, augment=True)
    dataset.aug_prob = 1.0
    first, again, other = dataset[0, 1], dataset[0, 1], dataset[0, 2]  # second read is cached
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert not torch.equal(first[0], other[0])
