"""Cloud engine: Google Gemini (a vision-language model used as an OCR engine).

Differences from on-device OCR that the benchmark must account for:
  * latency is end-to-end (encode + upload + queue + generation + download);
  * the output is generated text, not detected boxes: no line boxes or
    confidences, and a VLM can paraphrase, "correct" or skip text;
  * results can vary between calls; temperature is fixed at 0 to reduce this.

Needs GEMINI_API_KEY in the environment. List the models your key can use:
    python -m docai.engines.gemini_engine --list-models
"""
from __future__ import annotations

import os
import re
import time

import cv2
import numpy as np

from ..env import load_env
from .base import OCREngine, TextLine

PROMPT = (
    "Transcribe all text in this document image exactly as written. "
    "Output plain text only, one output line per visual line of the document, top to bottom. "
    "Within a line, go left to right and separate table cells or columns with a single space. "
    "Do not use markdown. Do not add, correct, translate, summarise or explain anything."
)
RETRYABLE = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE",
             "ConnectError", "getaddrinfo", "Timeout", "RemoteProtocolError")  # transient network failures


def clean_output(text: str) -> str:
    """Strip markdown the model may emit despite the prompt (fences, bold, table pipes, headings)."""
    lines = []
    for line in text.replace("\r", "").split("\n"):
        if line.strip().startswith("```"):
            continue
        if re.fullmatch(r"[\s|:\-]+", line) and "-" in line:     # markdown table separator row
            continue
        line = re.sub(r"^\s*#{1,6}\s+", "", line)
        line = line.replace("**", "").replace("__", "")
        line = re.sub(r"\s*\|\s*", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


class GeminiEngine(OCREngine):
    runs_on = "cloud"

    def _load(self) -> None:
        from google import genai
        from google.genai import types
        load_env()
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Create a key in Google AI Studio and put it in the "
                               "project's .env file (see .env.example), never in engines.toml or the code.")
        if not self.config.get("model") or self.config["model"] == "SET-ME":
            raise RuntimeError("Set 'model' for this engine in engines.toml "
                               "(see: python -m docai.engines.gemini_engine --list-models).")
        self._client = genai.Client()
        thinking = None
        if "thinking_level" in self.config:
            thinking = types.ThinkingConfig(thinking_level=self.config["thinking_level"])
        elif "thinking_budget" in self.config:
            thinking = types.ThinkingConfig(thinking_budget=self.config["thinking_budget"])
        self._gen_config = types.GenerateContentConfig(
            temperature=self.config.get("temperature", 0.0), thinking_config=thinking,
            max_output_tokens=self.config.get("max_output_tokens"))
        self._types = types

    def _predict(self, image: np.ndarray) -> tuple[list[TextLine], dict]:
        ok, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        part = self._types.Part.from_bytes(data=png.tobytes(), mime_type="image/png")
        max_retries = self.config.get("max_retries", 5)
        waited = 0.0
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.config["model"], contents=[part, PROMPT], config=self._gen_config)
                call_s = time.perf_counter() - t0
                break
            except Exception as e:  # rate limits / transient server errors: back off and retry
                if attempt == max_retries or not any(code in f"{type(e).__name__} {e}" for code in RETRYABLE):
                    raise
                pause = min(60, 2 ** attempt * 2)
                time.sleep(pause)
                waited += time.perf_counter() - t0
        raw = resp.text or ""
        usage = resp.usage_metadata
        meta = {
            "model_version": getattr(resp, "model_version", None),
            "call_s": call_s,                      # the successful call only
            "retries": attempt, "retry_wait_s": waited,
            "upload_bytes": int(png.size),
            "input_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
            "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
            "raw_changed_by_cleanup": clean_output(raw) != raw.strip(),
        }
        return [TextLine(t) for t in clean_output(raw).split("\n") if t], meta

    def predict(self, image):
        # Report latency as the successful call only; time spent waiting on rate limits is kept in meta.
        result = super().predict(image)
        result.latency_s = result.meta["call_s"]
        return result


def list_models() -> None:
    from google import genai
    load_env()
    client = genai.Client()
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            print(f"{m.name.removeprefix('models/'):45s} {m.display_name}")


if __name__ == "__main__":
    import sys
    if "--list-models" in sys.argv:
        list_models()
