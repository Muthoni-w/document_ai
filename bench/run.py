"""Run engines over the benchmark and store per-image results.

    python bench/run.py --engines rapidocr,rapidocr-en,rapidocr-v5
    python bench/run.py --engines gemini --allow-cloud --where degradation=clean

Results go to results/<engine>.jsonl (one row per image) and are resumable:
images already scored for an engine are skipped. Engines run one after another,
never concurrently, so latencies are not distorted by competition for the CPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docai.engines import get_engine  # noqa: E402
from docai.eval.metrics import score  # noqa: E402

WARMUP_RUNS = 2


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def environment() -> dict:
    import onnxruntime
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(), "onnxruntime": onnxruntime.__version__,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", required=True, help="comma-separated names from engines.toml")
    ap.add_argument("--data", default="data/bench")
    ap.add_argument("--out", default="results")
    ap.add_argument("--where", action="append", default=[], help="filter, e.g. degradation=clean")
    ap.add_argument("--limit", type=int, help="max images per engine (for quick trials)")
    ap.add_argument("--allow-cloud", action="store_true")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)
    manifest = [json.loads(l) for l in open(data / "manifest.jsonl")]
    for cond in args.where:
        k, v = cond.split("=")
        manifest = [m for m in manifest if str(m[k]) == v]
    if args.limit:
        manifest = manifest[: args.limit]
    gts = {}
    (out / "environment.json").write_text(json.dumps(environment(), indent=1))

    for name in args.engines.split(","):
        engine = get_engine(name)
        if engine.runs_on == "cloud" and not args.allow_cloud:
            print(f"skip {name}: cloud engine, pass --allow-cloud to send the synthetic images")
            continue
        res_path = out / f"{name}.jsonl"
        # Only successful rows count as done, so failed images are retried on the next run.
        prior = [json.loads(l) for l in open(res_path)] if res_path.exists() else []
        done = {r["image"] for r in prior if "error" not in r}
        if len(prior) > len(done):   # drop stale failure rows before retrying them
            res_path.write_text("".join(json.dumps(r) + "\n" for r in prior if "error" not in r))
        todo = [m for m in manifest if m["image"] not in done]
        print(f"\n== {name}: {len(todo)} to run ({len(done)} already done)")
        if not todo:
            continue

        engine.load()
        if engine.runs_on == "device":          # warm-up: first calls include one-off allocation costs
            warm = load_rgb(data / todo[0]["image"])
            for _ in range(WARMUP_RUNS):
                engine.predict(warm)
        (out / f"{name}.info.json").write_text(json.dumps(engine.describe(), indent=1, default=str))

        t_start = time.perf_counter()
        with open(res_path, "a") as f:
            for i, m in enumerate(todo, 1):
                gt = gts.setdefault(m["doc_id"], json.loads((data / "gt" / f"{m['doc_id']}.json").read_text()))
                try:
                    r = engine.predict(load_rgb(data / m["image"]))
                except Exception as e:  # record failures instead of losing the run
                    row = {**m, "engine": name, "error": repr(e)}
                else:
                    row = {**m, "engine": name, "latency_s": r.latency_s, "n_lines": len(r.lines),
                           **score(r.text, gt["lines"], gt["fields"]), "pred": r.text, "meta": r.meta}
                f.write(json.dumps(row) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(todo):
                    el = time.perf_counter() - t_start
                    print(f"  {i}/{len(todo)}  {el:.0f}s elapsed, ~{el / i * (len(todo) - i):.0f}s left")


if __name__ == "__main__":
    main()
