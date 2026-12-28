"""Tables 3 to 6 of the paper, with measured and published values clearly separated."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..models.network import MAIN_MODEL, VARIANTS
from ..regions import REGIONS

DICE = [f"Dice_{r}" for r in REGIONS]

PAPER_ABLATION = {
    "U-Net": (87.00, 76.20, 70.03),
    "AmdU-Net": (91.85, 75.05, 70.55),
    "ARmdU-Net": (89.35, 84.71, 79.70),
    "AREmdU-Net": (94.79, 89.13, 86.90),
}
PAPER_CROSS_VALIDATION = (94.79, 91.09, 86.90)  # table 5; its CT differs from table 3
PAPER_COMPARISON = {
    "BraTS2018": [
        ("Chen et al. [50]", "3D separable U-Net", 88.8, 80.8, 78.3),
        ("Wang et al. [51]", "Standard CNN based approach", 87.3, 78.3, 75.4),
        ("Chandra et al. [52]", "Contextual awareness-based 3D CNN", 90.1, 81.3, 76.7),
        ("Zhou et al. [53]", "Pyramid 3D FCN, atrous convolution", 86.58, 76.88, 74.43),
        ("Zhang et al. [54]", "Fusion of cross-modality features", 90.30, 83.6, 79.1),
        ("Zheng Huang [55]", "GCAUNet", 90.90, 84.5, 81.3),
        ("Paper", "AREmdU-Net", 91.13, 84.95, 87.45),
    ],
    "BraTS2021": [
        ("Bukhari et al.", "E1D3", 91.9, 86.5, 82.0),
        ("Hatamizadeh et al. [56]", "Swin UNETR", 92.60, 88.50, 85.80),
        ("Paper", "AREmdU-Net", 92.33, 89.99, 89.17),
    ],
}


def ablation_table(cv: pd.DataFrame) -> pd.DataFrame:
    """Table 3. Only folds finished by every listed model count, so the comparison is fair."""
    models = [m for m in VARIANTS if m in set(cv["model"])]
    common = set.intersection(*(set(cv.loc[cv["model"] == m, "fold"]) for m in models))
    rows = cv[cv["fold"].isin(common)]
    table = rows.groupby("model")[DICE].mean().mul(100).reindex(models)
    table.columns = [f"{r} measured" for r in REGIONS]
    for i, r in enumerate(REGIONS):
        table[f"{r} paper"] = [PAPER_ABLATION[m][i] for m in models]
    table["folds used"] = len(common)
    return table.round(2)


def cross_validation_table(cv: pd.DataFrame) -> pd.DataFrame:
    """Table 5."""
    folds = cv[cv["model"] == MAIN_MODEL].groupby("fold")[DICE].mean().mul(100)
    folds.columns = REGIONS
    table = folds.rename(index=lambda k: f"fold {k}")
    table.loc["mean"] = folds.mean()
    table.loc["std between folds"] = folds.std()
    table.loc["paper (BraTS 2021)"] = PAPER_CROSS_VALIDATION
    return table.round(2)


def holdout_table(holdout: pd.DataFrame) -> pd.DataFrame:
    """Section 4.2 metrics on patients never used for training or model selection."""
    return pd.DataFrame({
        r: {
            "Dice mean": holdout[f"Dice_{r}"].mean() * 100,
            "Dice median": holdout[f"Dice_{r}"].median() * 100,
            "Dice std": holdout[f"Dice_{r}"].std() * 100,
            "Sensitivity mean": holdout[f"Sens_{r}"].mean() * 100,
            "PPV mean": holdout[f"PPV_{r}"].mean() * 100,
        } for r in REGIONS
    }).round(2)


def comparison_table(holdout: pd.DataFrame, reference: str, dataset: str) -> pd.DataFrame:
    """Tables 4 and 6. Published rows are copied from the paper, not retrained."""
    rows = [(*r[:2], f"{reference} (from paper)", *r[2:]) for r in PAPER_COMPARISON[reference]]
    measured = (holdout[DICE].mean() * 100).round(2)
    rows.append(("This code", MAIN_MODEL, f"{dataset} held-out (measured)", *measured))
    return pd.DataFrame(rows, columns=["Reference", "Method", "Data", *REGIONS])


def save_table(table: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index)
    print(f"\n{path.stem}\n{table.to_string(index=index)}")
