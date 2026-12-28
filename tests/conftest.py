"""A tiny synthetic BraTS-like dataset; no download needed."""

import nibabel as nib
import numpy as np
import pytest

from aremdunet.config import load_config

SUFFIX = {"t1n": 1.0, "t1c": 2.0, "t2w": 1.5, "t2f": 3.0}


def write_case(root, cid, seed, labelled=True):
    rng = np.random.default_rng(seed)
    shape = (72, 76, 60)  # the brain is smaller than one patch along the last axis
    grid = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"))
    brain = (((grid.T - np.array(shape) / 2) / (np.array(shape) / 2.2)) ** 2).sum(-1).T < 1
    distance = np.sqrt(((grid.T - rng.integers(28, 40, 3)) ** 2).sum(-1)).T
    seg = np.zeros(shape, np.uint8)
    for radius, label in ((14, 2), (9, 3), (5, 1)):
        seg[distance < radius] = label
    folder = root / cid
    folder.mkdir(parents=True)
    for suffix, gain in SUFFIX.items():
        image = (100 + 40 * gain * seg + rng.normal(0, 5, shape)) * brain
        nib.save(nib.Nifti1Image(image.astype(np.float32), np.eye(4)),
                 folder / f"{cid}-{suffix}.nii.gz")
    if labelled:
        nib.save(nib.Nifti1Image(seg, np.eye(4)), folder / f"{cid}-seg.nii.gz")


@pytest.fixture(scope="session")
def raw_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    for i in range(7):
        write_case(root, f"BraTS-GLI-{i:05d}-000", i)
    write_case(root, "BraTS-GLI-00000-001", 50)  # second scan of patient 0
    write_case(root, "BraTS-GLI-00090-100", 51)  # post-treatment
    write_case(root, "BraTS-GLI-00099-000", 52, labelled=False)
    return root


@pytest.fixture
def overrides(raw_data, tmp_path):
    return [
        f"data.root={raw_data.as_posix()}", f"data.cache_dir={(tmp_path / 'cache').as_posix()}",
        "data.folds=2", f"train.output_dir={(tmp_path / 'out').as_posix()}",
        "model.features=[4,4,4,8,8,8]", "model.attention_filters=4", "train.patch_size=64",
        "train.effective_batch=2", "train.micro_batch=1", "train.max_epochs=2",
        "runtime.num_workers=0",
    ]


@pytest.fixture
def cfg(overrides):
    return load_config(None, overrides)
