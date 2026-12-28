"""Finds BraTS cases on disk and works out their label scheme."""

from __future__ import annotations

import logging
import os
import re
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

log = logging.getLogger("aremdunet")

MODALITIES = ("t1", "t1gd", "t2", "flair")
TOKENS = {
    "t1n": "t1", "t1": "t1", "t1c": "t1gd", "t1ce": "t1gd", "t1gd": "t1gd",
    "t2w": "t2", "t2": "t2", "t2f": "flair", "flair": "flair", "seg": "seg",
}
NAME_RE = re.compile(
    r"^(.*?)[-_](t1n|t1ce|t1c|t1gd|t1|t2w|t2f|t2|flair|seg)\.nii(\.gz)?$", re.IGNORECASE
)
Files = dict[str, str]


def scan(root: str | Path) -> dict[str, Files]:
    """Every case below ``root`` that has all four modalities."""
    found: dict[str, Files] = defaultdict(dict)
    for folder, _, files in os.walk(root):
        for name in files:
            if match := NAME_RE.match(name):
                kind = TOKENS[match.group(2).lower()]
                found[match.group(1)].setdefault(kind, os.path.join(folder, name))
    return {k: v for k, v in sorted(found.items()) if all(m in v for m in MODALITIES)}


def extract_archives(root: str | Path) -> int:
    """Unpack every zip/tar below ``root`` next to itself, once. Returns how many were unpacked."""
    count = 0
    for archive in sorted(Path(root).rglob("*")):
        if not archive.is_file():
            continue
        is_zip = archive.name.lower().endswith(".zip")
        if not is_zip and not archive.name.lower().endswith((".tar", ".tar.gz", ".tgz")):
            continue
        dest = archive.with_name(archive.name.split(".")[0] + "_extracted")
        if (dest / ".done").exists():
            continue
        log.info("Extracting %s", archive.name)
        dest.mkdir(exist_ok=True)
        if is_zip:
            with zipfile.ZipFile(archive) as z:
                z.extractall(dest)
        else:
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")
        (dest / ".done").touch()
        count += 1
    return count


def cohort_of(cid: str) -> str:
    match = re.match(r"BraTS-([A-Za-z]+(?:-RT)?)-", cid)
    return match.group(1).upper() if match else "GLI"  # older names (2018-2021) are all glioma


def patient_of(cid: str) -> str:
    match = re.match(r"(BraTS-[A-Za-z\-]+-\d+)-\d+$", cid)
    return match.group(1) if match else cid


def is_post_treatment(cid: str) -> bool:
    match = re.match(r"BraTS-GLI-\d+-(\d+)$", cid)  # 2024 onward: time points 100 and above
    return bool(match) and int(match.group(1)) >= 100


def select_cases(cases: dict[str, Files], cohorts: list | None, pre_treatment_only: bool):
    """Returns (labelled, unlabelled) after the cohort and treatment filters."""
    if not cases:
        raise FileNotFoundError(
            "No case with all four modalities was found. Check data.root, or run "
            "'python main.py download'. Expected names such as BraTS-GLI-00000-000-t1n.nii.gz "
            "or BraTS2021_00000_t1.nii.gz."
        )
    log.info("Found %d cases: %s", len(cases), dict(Counter(map(cohort_of, cases))))
    # Paediatric labels have a different meaning, so that cohort needs an explicit request.
    keep = {k: v for k, v in cases.items()
            if (cohort_of(k) in cohorts if cohorts else cohort_of(k) != "PED")}
    if pre_treatment_only:
        keep = {k: v for k, v in keep.items() if not is_post_treatment(k)}
    labelled = {k: v for k, v in keep.items() if "seg" in v}
    log.info("Selected %d labelled and %d unlabelled cases", len(labelled),
             len(keep) - len(labelled))
    if not labelled:
        raise ValueError("No labelled case is left after filtering; check data.cohorts and "
                         "data.pre_treatment_only.")
    return labelled, {k: v for k, v in keep.items() if "seg" not in v}


def detect_enhancing_label(labelled: dict[str, Files], sample: int = 60) -> int:
    """BraTS 2018/2021 mark enhancing tumor with 4; from 2023 it is 3 (and 4 is a cavity)."""
    ids = sorted(labelled)
    seen: set[int] = set()
    for cid in ids[:: max(1, len(ids) // sample)][:sample]:
        seen.update(np.unique(np.asarray(nib.load(labelled[cid]["seg"]).dataobj)).astype(int))
    if not seen & {3, 4}:
        raise ValueError(f"Neither label 3 nor 4 occurs in the segmentations (found {seen}).")
    return 3 if 3 in seen else 4


def download(handle: str, root: str | Path) -> None:
    """Kaggle download, stored below ``root``."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    log.info("Free disk space: %.0f GB", shutil.disk_usage(root).free / 1e9)
    os.environ["KAGGLEHUB_CACHE"] = str(root)  # read when kagglehub is imported
    import kagglehub

    log.info("Dataset files: %s", kagglehub.dataset_download(handle))
    extract_archives(root)
