"""Command line: download, prepare, benchmark, train, evaluate, report, predict, all."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Config, load_config
from .data.cases import download
from .data.dataset import BratsData
from .engine.benchmark import benchmark
from .engine.inference import evaluate_run, predict_folder
from .engine.runs import open_run
from .engine.trainer import train_run
from .models.network import MAIN_MODEL, VARIANTS
from .utils import save_json, setup_device

log = logging.getLogger("aremdunet")
KAGGLE_DATASET = "dschettler8845/brats-2021-task1"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/paper.yaml", help="YAML file")
    common.add_argument("--set", nargs="+", default=[], metavar="SECTION.KEY=VALUE",
                        help="override settings, e.g. --set train.micro_batch=1")
    runs = argparse.ArgumentParser(add_help=False)
    runs.add_argument("--models", nargs="+", default=[MAIN_MODEL], choices=[*VARIANTS, "all"])
    runs.add_argument("--folds", nargs="+", type=int, help="default: every fold")

    parser = argparse.ArgumentParser(prog="main.py", description="AREmdU-Net for BraTS")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", parents=[common], help="get BraTS 2021 from Kaggle (13.4 GB)")
    p.add_argument("--dataset", default=KAGGLE_DATASET)
    sub.add_parser("prepare", parents=[common], help="preprocess and cache every scan once")
    sub.add_parser("benchmark", parents=[common], help="measure GPU speed and memory")
    for name, text in (("train", "train or resume"), ("all", "train, evaluate and report")):
        p = sub.add_parser(name, parents=[common, runs], help=text)
        p.add_argument("--overwrite", action="store_true",
                       help="delete the selected runs and start again")
    sub.add_parser("evaluate", parents=[common, runs], help="score whole scans")
    sub.add_parser("report", parents=[common], help="tables and figures of all finished runs")
    p = sub.add_parser("predict", parents=[common], help="segment new scans")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                   help="one or more best.pt files; several are averaged")
    return parser.parse_args(argv)


def setup_logging(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(folder / "log.txt", encoding="utf-8")],
        force=True,
    )


def run_benchmark(cfg: Config, device) -> None:
    result = benchmark(cfg, MAIN_MODEL, device)
    if result is None:
        print(f"micro_batch={cfg.train.micro_batch} does not fit in GPU memory; try a smaller one "
              "or runtime.checkpointing=true.")
        return
    print(f"{result['seconds_per_patch']:.3f} s per training patch, "
          f"peak GPU memory {result['peak_gb']:.1f} GB")
    print("Hours per epoch = that time x training patches / 3600, plus validation and loading.")


def execute(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.set)
    setup_logging(Path(cfg.train.output_dir))
    if args.command == "download":
        return download(args.dataset, cfg.data.root)
    if args.command == "prepare":
        return BratsData(cfg).build_cache(cfg.runtime.num_workers)

    device = setup_device(cfg.runtime)
    if args.command == "benchmark":
        return run_benchmark(cfg, device)
    if args.command == "predict":
        return predict_folder(cfg, args.checkpoints, args.input, args.output, device)

    data = BratsData(cfg)
    save_json(data.splits, Path(cfg.train.output_dir) / "splits.json")
    if args.command in ("train", "evaluate", "all"):
        models = list(VARIANTS) if "all" in args.models else args.models
        folds = range(cfg.data.folds) if args.folds is None else args.folds
        if bad := [k for k in folds if not 0 <= k < cfg.data.folds]:
            raise ValueError(f"Folds {bad} do not exist; there are {cfg.data.folds}.")
        runs = [open_run(cfg, data, m, k) for m in models for k in folds]
        if args.command != "evaluate":
            if args.overwrite:
                for run in runs:
                    run.delete()
            for run in runs:  # fail before hours of training, not after
                run.check()
            data.build_cache(cfg.runtime.num_workers)
        for run in runs:
            if args.command != "evaluate":
                train_run(cfg, data, run, device)
            if args.command != "train":
                evaluate_run(cfg, data, run, "cv", device)
                if run.model == MAIN_MODEL and run.fold == 0:
                    evaluate_run(cfg, data, run, "holdout", device)
    if args.command in ("report", "all"):
        from .reporting.report import build_report

        build_report(cfg, data, device)


def main(argv: list[str] | None = None) -> None:
    try:
        execute(parse_args(argv))
    except KeyboardInterrupt:
        sys.exit("Stopped. Run the same command again to resume after the last finished epoch.")
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        log.debug("Details", exc_info=True)
        sys.exit(f"Error: {error}")
