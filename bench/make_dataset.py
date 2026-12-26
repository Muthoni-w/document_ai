"""Build the benchmark dataset: clean documents + one-at-a-time degradations.

    python bench/make_dataset.py --per-type 10 --out data/bench

Writes:
  images/<doc_id>__<degradation>_<level>.png   greyscale PNG
  gt/<doc_id>.json                              ground-truth lines + fields + render metadata
  manifest.jsonl                                one row per image
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docai.data import degrade, synth  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/bench")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    rows = []
    for doc_type in synth.GENERATORS:
        for i in range(args.per_type):
            doc = synth.generate(doc_type, i, args.seed)
            (out / "gt" / f"{doc.doc_id}.json").write_text(json.dumps(
                {"doc_id": doc.doc_id, "doc_type": doc.doc_type, "lines": doc.lines,
                 "fields": doc.fields, "meta": doc.meta}, indent=1))
            clean = np.array(doc.image)
            variants = [("clean", 0, None, clean)]
            for kind, levels in degrade.LEVELS.items():
                for lvl, param in levels.items():
                    seed = zlib.crc32(f"{args.seed}-{doc.doc_id}-{kind}-{lvl}".encode())  # reproducible
                    variants.append((kind, lvl, param, degrade.apply(clean, kind, lvl, seed)))
            for kind, lvl, param, img in variants:
                name = f"{doc.doc_id}__{kind}_{lvl}.png"
                Image.fromarray(img).save(out / "images" / name, optimize=True)
                rows.append({"image": f"images/{name}", "doc_id": doc.doc_id, "doc_type": doc_type,
                             "degradation": kind, "level": lvl, "param": param,
                             "width": img.shape[1], "height": img.shape[0]})
            print(f"{doc.doc_id}: {len(doc.lines)} lines, {len(doc.fields)} fields")
    with open(out / "manifest.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"\n{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
