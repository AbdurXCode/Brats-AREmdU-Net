"""Training curves, ablation chart and example segmentations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; works without a display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from ..config import Config  # noqa: E402
from ..data.dataset import BratsData, crop_patch  # noqa: E402
from ..engine.inference import load_model, predict_volume  # noqa: E402
from ..engine.runs import Run  # noqa: E402
from ..regions import REGIONS, fuse, region_targets  # noqa: E402
from .tables import DICE  # noqa: E402

# Colorblind-safe order; each entity keeps its color.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def training_curves(runs: list[Run], path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    for run in runs:
        h = pd.read_csv(run.history)
        color = PALETTE[run.fold % len(PALETTE)]
        left.plot(h["epoch"], h["val_loss"], color=color, lw=2)
        left.plot(h["epoch"], h["train_loss"], color=color, lw=1.2, ls="--")
        dice = h[[f"val_{r}" for r in REGIONS]].mean(axis=1) * 100
        right.plot(h["epoch"], dice, color=color, lw=2, label=f"Fold {run.fold}")
    left.set(title="Loss", xlabel="Epoch", ylabel="Soft Dice + cross-entropy")
    left.legend(handles=[Line2D([], [], color=INK, lw=2, label="Validation"),
                         Line2D([], [], color=INK, lw=1.2, ls="--", label="Training")])
    right.set(title="Validation patch Dice, mean of WT, CT and EN", xlabel="Epoch",
              ylabel="Dice (%)")
    right.legend()
    for ax in (left, right):
        ax.grid(True, axis="y")
        ax.xaxis.get_major_locator().set_params(integer=True)
    _save(fig, path)


def ablation_chart(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / len(table)
    for i, model in enumerate(table.index):
        x = np.arange(3) + (i - (len(table) - 1) / 2) * width
        bars = ax.bar(x, table.loc[model, [f"{r} measured" for r in REGIONS]], width * 0.9,
                      color=PALETTE[i], label=model)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=INK, padding=2)
    ax.set_xticks(range(3), REGIONS)
    ax.set(ylim=(0, 105), ylabel="Dice (%)", title="Ablation study, measured")
    ax.grid(True, axis="y")
    ax.legend(ncol=len(table), loc="upper center", bbox_to_anchor=(0.5, -0.08))
    _save(fig, path)


def _attention(net: torch.nn.Module, patch: np.ndarray, device: torch.device) -> np.ndarray:
    """Coefficients of the last attention gate of the EN path."""
    gate, inputs = net.paths[-1].blocks[-1].ag, []
    hook = gate.register_forward_pre_hook(lambda _, args: inputs.extend(args))
    with torch.inference_mode():
        net(torch.from_numpy(patch)[None].to(device))
        alpha = gate.coefficients(*inputs)[0, 0]
    hook.remove()
    return alpha.float().cpu().numpy()


def example_figure(cfg: Config, data: BratsData, run: Run, holdout: pd.DataFrame,
                   device: torch.device, path: Path) -> None:
    """Best, median and worst held-out scan by mean Dice, so nothing is cherry-picked."""
    net, info = load_model(run.best, device)
    size = info["patch_size"]
    ranked = holdout.assign(mean=holdout[DICE].mean(axis=1)).sort_values("mean")
    colors = ListedColormap(PALETTE[:3])
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    picks = {"Best": -1, "Median": len(ranked) // 2, "Worst": 0}
    for row, (name, position) in zip(axes, picks.items(), strict=True):
        case = ranked.iloc[position]
        x, y = data.load(case["case"])
        x, y = np.array(x, dtype=np.float32), np.array(y)
        prob = predict_volume(net, x, cfg, device, size)
        # Nested masks add up to 1 edema, 2 core, 3 enhancing.
        pred = fuse(prob, cfg.infer.threshold).sum(0).cpu().numpy()
        true = region_targets(torch.from_numpy(y)[None])[0].sum(0).numpy()
        tumor = np.argwhere(true > 0)
        center = tumor.mean(0) if len(tumor) else np.array(y.shape) / 2
        corner = [int(np.clip(c - size // 2, 0, max(n - size, 0)))
                  for c, n in zip(center, y.shape, strict=True)]
        attention = _attention(net, crop_patch(x, y, size, corner)[0], device)
        z = int((true > 0).sum((0, 1)).argmax()) if len(tumor) else y.shape[2] // 2
        flair = np.rot90(x[3, :, :, z])
        row[0].set_title(f"{name}: FLAIR (mean Dice {case['mean'] * 100:.1f})")
        for ax, mask, title in ((row[0], None, None), (row[1], true, "Ground truth"),
                                (row[2], pred, run.model)):
            ax.imshow(flair, cmap="gray")
            if mask is not None:
                shown = np.rot90(mask[:, :, z])
                ax.imshow(np.ma.masked_equal(shown, 0), cmap=colors, vmin=1, vmax=3, alpha=0.65,
                          interpolation="nearest")
                ax.set_title(title)
        shown = np.rot90(attention[:, :, int(np.clip(z - corner[2], 0, size - 1))])
        image = row[3].imshow(shown, cmap="Blues", vmin=0, vmax=1)
        row[3].set_title("EN attention (tumor patch)")
        fig.colorbar(image, ax=row[3], fraction=0.046)
    for ax in axes.flat:
        ax.axis("off")
    labels = ("Edema", "Necrotic core", "Enhancing tumor")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PALETTE, labels, strict=False)],
               loc="lower center", ncol=3)
    _save(fig, path)
