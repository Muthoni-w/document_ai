"""Common interface every OCR engine implements.

Keeping one small contract (image in -> OCRResult out) is what lets the
benchmark compare any number of on-device and cloud models on equal terms.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass
class TextLine:
    text: str
    box: list[list[float]] | None = None  # 4 corner points, if the engine provides them
    confidence: float | None = None


@dataclass
class OCRResult:
    engine: str
    text: str                      # full page text, one visual line per row
    lines: list[TextLine]
    latency_s: float               # wall-clock time for predict(), excluding model load
    meta: dict = field(default_factory=dict)  # engine-specific extras (tokens, retries...)


class OCREngine(ABC):
    """Subclass this and register it in engines.toml to add a model."""

    runs_on: Literal["device", "cloud"] = "device"

    def __init__(self, name: str, **config):
        self.name = name
        self.config = config
        self.load_time_s: float | None = None
        self._loaded = False

    def load(self) -> None:
        """Load the model once. Timed separately so cold start is not mixed into latency."""
        if self._loaded:
            return
        t0 = time.perf_counter()
        self._load()
        self.load_time_s = time.perf_counter() - t0
        self._loaded = True

    def predict(self, image: np.ndarray) -> OCRResult:
        """image: RGB uint8 array (H, W, 3)."""
        self.load()
        t0 = time.perf_counter()
        lines, meta = self._predict(image)
        latency = time.perf_counter() - t0
        text = "\n".join(line.text for line in lines)
        return OCRResult(self.name, text, lines, latency, meta)

    def describe(self) -> dict:
        return {"engine": self.name, "class": type(self).__name__,
                "runs_on": self.runs_on, "load_time_s": self.load_time_s, **self.config}

    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def _predict(self, image: np.ndarray) -> tuple[list[TextLine], dict]: ...


def group_into_lines(items: list[TextLine], overlap: float = 0.5) -> list[TextLine]:
    """Merge word/segment boxes into visual lines (top-to-bottom, left-to-right).

    Detectors return text segments in arbitrary order; ground truth is written
    as visual lines, so reading order must be reconstructed the same way for
    every box-producing engine.
    """
    def y_range(it):
        ys = [p[1] for p in it.box]
        return min(ys), max(ys)

    def x_min(it):
        return min(p[0] for p in it.box)

    rows: list[list[TextLine]] = []
    for it in sorted(items, key=lambda i: sum(y_range(i)) / 2):
        top, bot = y_range(it)
        placed = False
        if rows:
            r_top = min(y_range(i)[0] for i in rows[-1])
            r_bot = max(y_range(i)[1] for i in rows[-1])
            inter = min(bot, r_bot) - max(top, r_top)
            if inter > overlap * min(bot - top, r_bot - r_top):
                rows[-1].append(it)
                placed = True
        if not placed:
            rows.append([it])

    merged = []
    for row in rows:
        row.sort(key=x_min)
        confs = [i.confidence for i in row if i.confidence is not None]
        pts = [p for i in row for p in i.box]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        merged.append(TextLine(
            text=" ".join(i.text for i in row),
            box=[[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]],
            confidence=sum(confs) / len(confs) if confs else None,
        ))
    return merged
