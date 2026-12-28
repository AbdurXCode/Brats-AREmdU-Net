# AREmdU-Net: brain tumor segmentation

PyTorch implementation of *Brain Tumor Segmentation Using Deep Neural Networks*: a 3D U-Net with a
residual encoder, attention gates and three decoder paths, one each for whole tumor (WT), tumor
core (CT) and enhancing tumor (EN). It runs locally on Windows or Linux with an NVIDIA GPU.

## Install

Python 3.10 or newer. In the Cursor terminal (PowerShell), from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Then select `.venv` with `Ctrl+Shift+P` > *Python: Select Interpreter*. If activation is blocked,
use `.venv\Scripts\python` in place of `python`.

## Run

```powershell
python main.py benchmark                                    # GPU speed and memory, no data needed
python main.py download                                     # BraTS 2021 from Kaggle into data/raw
python main.py all --config configs/quick.yaml --folds 0    # smoke test on 40 patients
python main.py prepare                                      # preprocess every scan once
python main.py train --folds 0                              # AREmdU-Net, one fold
python main.py all --models all                             # full experiment: 4 models x 5 folds
```

`download` fetches `dschettler8845/brats-2021-task1` (13.4 GB) and unpacks it. Allow about 70 GB of
free disk space for the archive, the unpacked scans and the cache. Other datasets must contain
original BraTS NIfTI scans (`.nii` or `.nii.gz`) with all four modalities.

If you already have the data, skip `download` and set `data.root` in `configs/paper.yaml`.
The benchmark, the smoke test and one-fold training are also in Cursor's *Run and Debug* panel.

| Command | Purpose |
|---|---|
| `train` | Train; the same command resumes after an interruption |
| `evaluate` | Score whole scans of the validation fold and the held-out patients |
| `report` | Tables 3 to 6, training curves and example images of all finished runs |
| `predict` | Segment new scans: `--input DIR --output DIR --checkpoints best.pt [...]` |

Change any setting in the YAML file or on the command line, e.g. `--set train.micro_batch=1`.

## Structure

```
main.py                 entry point
configs/                paper.yaml (full experiment), quick.yaml (smoke test)
src/aremdunet/
  config.py             typed settings with validation
  models/               blocks.py (residual, attention, decoder), network.py (4 variants)
  data/                 finding cases, preprocessing, patient splits, patches
  engine/               training, inference, run protection, benchmark
  losses.py  metrics.py  regions.py
  reporting/            tables and figures
tests/                  run with: pip install pytest; python -m pytest
```

Results go to `outputs/<experiment>/`: `runs/` (weights, history, scores per scan), `report/` and
`splits.json`. Data, weights and results are ignored by git.

## Speed and memory

Measured with the full network on 96³ patches on an RTX 5070 Laptop GPU (8 GB):

| `micro_batch` | Extra setting | Seconds per patch | Peak memory |
|---|---|---|---|
| 1 | | 0.20 | 3.1 GB |
| **2 (default)** | | **0.19** | **5.7 GB** |
| 4 | | 0.19 | 7.4 GB |
| 2 | `runtime.checkpointing=true` | 0.25 | 4.3 GB |
| 1 | `runtime.amp=off` | 0.32 | 7.1 GB |

- Preprocessed scans are cached and memory-mapped, so a patch is read without loading the scan.
  Expect very roughly 30 MB per scan; caching stops when less than 10 GB of disk is free.
- Gradient accumulation keeps the paper's batch size of 32 at any `micro_batch`. If memory runs
  out, `micro_batch` is halved and training continues from the last finished epoch.

## Reproducibility

- Splits are made by patient and depend only on `data.split_seed`. Changing `train.seed` never
  moves a patient.
- A run records its settings and split. Resuming, scoring or reporting it with others is refused,
  so held-out patients cannot leak into training. `--overwrite` deletes a run and starts again.

## Choices where the paper is unclear

| Topic | Paper | Here |
|---|---|---|
| Padding | Mostly p=0 | p=1; with p=0 the sizes in table 2 are impossible |
| Downsampling | Max-pooling or strided conv | Strided conv (table 2) |
| Normalization | Batch or instance norm | Instance norm; batch norm in the output block (table 2) |
| Base block | 400 or 800 features | 400 (table 2) |
| Attention gate join | Concatenate or add | Add (the sizes in figure 8) |
| Attention gate inputs | Text swaps `x` and `g` | `x` = encoder, `g` = decoder |
| Residual join | Add or concatenate | Add (figure 9) |
| Residual in input block | Figure 10 only | Included |
| Mask fusion | Hierarchy or averaging | Threshold, then EN inside CT inside WT (section 3.1.4) |
| Not given | Learning rate rule, maximum epochs, patches per case | Marked `[ours]` in `configs/paper.yaml` |

## Reporting results

- Never report `quick.yaml` scores.
- State which data was used, and that the scores come from held-out labelled patients, not the
  official BraTS validation server. They are therefore not directly comparable with the paper's.
- The best epoch is chosen on the validation fold, so cross-validation scores are slightly
  optimistic. The held-out scores are not affected.
- One patch per case gives few weight updates per epoch (about 33 for 1,050 training scans). If
  the loss is still falling at the end, raise `train.patches_per_case`.
