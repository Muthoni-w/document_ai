"""Command-line entry point.

    python -m docai engines
    python -m docai process <image> [--engine rapidocr] [--allow-cloud] [--json]

Cloud engines refuse to run unless --allow-cloud is given, so a sensitive
document can never be uploaded by accident (privacy by default).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image

from .engines import engine_configs, get_engine


def cmd_engines(_args) -> None:
    for name, cfg in engine_configs().items():
        print(f"{name:20s} {cfg['class']}")


def cmd_process(args) -> int:
    engine = get_engine(args.engine)
    if engine.runs_on == "cloud" and not args.allow_cloud:
        print(f"'{args.engine}' sends the image to a cloud service. "
              "Re-run with --allow-cloud if that is acceptable for this document.", file=sys.stderr)
        return 2

    image = np.array(Image.open(args.image).convert("RGB"))
    engine.load()
    result = engine.predict(image)

    if args.json:
        print(json.dumps({
            "engine": result.engine, "runs_on": engine.runs_on,
            "load_time_s": engine.load_time_s, "latency_s": result.latency_s,
            "text": result.text, "meta": result.meta,
            "lines": [{"text": l.text, "confidence": l.confidence} for l in result.lines],
        }, indent=2))
    else:
        print(result.text)
        print(f"\n--- {result.engine} ({engine.runs_on}) | load {engine.load_time_s:.2f}s "
              f"| inference {result.latency_s:.2f}s | {len(result.lines)} lines", file=sys.stderr)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="docai")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("engines", help="list configured engines").set_defaults(func=cmd_engines)
    pp = sub.add_parser("process", help="run OCR on one image")
    pp.add_argument("image")
    pp.add_argument("--engine", default="rapidocr")
    pp.add_argument("--allow-cloud", action="store_true")
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(func=cmd_process)
    args = p.parse_args()
    sys.exit(args.func(args) or 0)
