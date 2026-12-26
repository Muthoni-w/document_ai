"""Engine registry, driven by engines.toml.

Adding a model = write one OCREngine subclass + add one [section] to engines.toml.
Variants of the same model (different weights, thresholds, threads) are just
extra sections with different parameters, so they can be benchmarked side by side.
"""
from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

from .base import OCREngine, OCRResult, TextLine

CONFIG_PATH = Path(__file__).resolve().parents[2] / "engines.toml"


def engine_configs(path: Path = CONFIG_PATH) -> dict[str, dict]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_engine(name: str, path: Path = CONFIG_PATH) -> OCREngine:
    configs = engine_configs(path)
    if name not in configs:
        raise KeyError(f"Unknown engine '{name}'. Available: {', '.join(configs)}")
    params = dict(configs[name])
    module_name, cls_name = params.pop("class").split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)  # lazy: cloud SDKs load only when used
    return cls(name, **params)


__all__ = ["OCREngine", "OCRResult", "TextLine", "engine_configs", "get_engine"]
