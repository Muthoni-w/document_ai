"""On-device engine: PaddleOCR PP-OCRv4 (detector + recogniser) on ONNX Runtime, via RapidOCR."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import OCREngine, TextLine, group_into_lines


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RapidOCREngine(OCREngine):
    runs_on = "device"

    def _load(self) -> None:
        from rapidocr_onnxruntime import RapidOCR
        # Any key in engines.toml other than "class" is passed straight to RapidOCR
        # (e.g. det_model_path, rec_model_path, intra_op_num_threads).
        # Relative model paths are resolved against the project root.
        params = {k: str(PROJECT_ROOT / v) if k.endswith("_model_path") and not Path(v).is_absolute() else v
                  for k, v in self.config.items()}
        self._ocr = RapidOCR(**params)

    def _predict(self, image: np.ndarray) -> tuple[list[TextLine], dict]:
        result, _ = self._ocr(image[:, :, ::-1])  # RapidOCR expects BGR
        segments = [TextLine(text=t, box=b, confidence=float(s)) for b, t, s in (result or [])]
        return group_into_lines(segments), {"segments": len(segments)}
