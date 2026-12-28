"""Typed configuration: defaults, then a YAML file, then ``section.key=value`` overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    name: str = "BraTS2025"
    root: str = "data/raw"
    cache_dir: str = "data/cache"
    cohorts: list | None = field(default_factory=lambda: ["GLI"])
    pre_treatment_only: bool = True
    enhancing_label: Any = "auto"
    norm_region: str = "image"
    max_patients: int | None = None
    split_seed: int = 42
    folds: int = 5
    holdout_frac: float = 0.15


@dataclass
class ModelConfig:
    features: list = field(default_factory=lambda: [25, 50, 100, 200, 400, 800])
    attention_filters: int = 50
    leaky_slope: float = 0.01


@dataclass
class TrainConfig:
    output_dir: str = "outputs/paper"
    seed: int = 42
    patch_size: int = 96
    patches_per_case: int = 1
    effective_batch: int = 32
    micro_batch: int = 2
    max_epochs: int = 200
    early_stop: int = 30
    lr: float = 0.01
    momentum: float = 0.99
    weight_decay: float = 1e-6
    poly_power: float = 0.9
    grad_clip: float = 12.0
    aug_prob: float = 0.5


@dataclass
class RuntimeConfig:
    num_workers: int = 4
    amp: str = "auto"
    checkpointing: bool = False
    gpu_memory_fraction: float = 0.9


@dataclass
class InferConfig:
    overlap: float = 0.5
    window_batch: int = 4
    threshold: float = 0.5


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    infer: InferConfig = field(default_factory=InferConfig)

    def validate(self) -> Config:
        d, t = self.data, self.train
        rules = {
            "data.norm_region must be image or brain": d.norm_region in ("image", "brain"),
            "data.enhancing_label must be auto, 3 or 4": d.enhancing_label in ("auto", 3, 4),
            "data.folds must be at least 2": d.folds >= 2,
            "data.holdout_frac must be between 0 and 1": 0 < d.holdout_frac < 1,
            "model.features needs six values": len(self.model.features) == 6,
            "train.patch_size must be a multiple of 32, at least 64":
                t.patch_size >= 64 and t.patch_size % 32 == 0,
            "train.effective_batch must be a multiple of train.micro_batch":
                t.micro_batch >= 1 and t.effective_batch % t.micro_batch == 0,
            "runtime.amp must be auto, bf16, fp16 or off":
                self.runtime.amp in ("auto", "bf16", "fp16", False, "off"),
            "infer.overlap must be in [0, 1)": 0 <= self.infer.overlap < 1,
        }
        broken = [message for message, ok in rules.items() if not ok]
        if broken:
            raise ValueError("Invalid configuration: " + "; ".join(broken))
        return self


def _apply(cfg: Config, layer: dict) -> None:
    for section_name, values in layer.items():
        section = getattr(cfg, section_name, None)
        if not dataclasses.is_dataclass(section):
            raise ValueError(f"Unknown configuration section: {section_name}")
        defaults = type(section)()
        for key, value in (values or {}).items():
            if not hasattr(defaults, key):
                raise ValueError(f"Unknown configuration key: {section_name}.{key}")
            if isinstance(getattr(defaults, key), float):
                value = float(value)  # YAML reads 1e-6 as text
            setattr(section, key, value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        _apply(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    for item in overrides or []:
        name, equals, value = item.partition("=")
        section, dot, key = name.partition(".")
        if not (equals and dot):
            raise ValueError(f"Override must look like section.key=value, got: {item}")
        _apply(cfg, {section: {key: yaml.safe_load(value)}})
    return cfg.validate()
