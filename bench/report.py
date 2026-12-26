"""Aggregate results/*.jsonl into results/summary.md + charts.

    python bench/report.py

Works for any set of engines present in results/, so a new model shows up
automatically once bench/run.py has produced its .jsonl file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docai.data.degrade import LEVELS, UNITS  # noqa: E402
from docai.engines import engine_configs, get_engine  # noqa: E402
from docai.eval.metrics import field_category  # noqa: E402

RESULTS = Path("results")
DEGRADATIONS = list(LEVELS)
# Fixed colour per engine (colour follows the entity, never its rank); validated palette slots in order.
# Only 3 slots validate all-pairs (small multiples), so charts show at most 3 on-device engines;
# every engine still appears in the tables.
PALETTE = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
CHART_DEVICE = ["rapidocr-en", "rapidocr-v5", "rapidocr-v5-nocls"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
N_BOOT = 2000


RUNS_ON: dict[str, str] = {}


def load() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS.glob("*.jsonl")):
        rows += [json.loads(l) for l in open(p)]
    df = pd.DataFrame(rows)
    order = [e for e in engine_configs() if e in set(df.engine)]
    df["engine"] = pd.Categorical(df.engine, order, ordered=True)
    RUNS_ON.update({e: get_engine(e).runs_on for e in order})   # class attribute; no model is loaded
    return df


def boot_ci(df: pd.DataFrame, col: str, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling whole documents (images of one document are not independent)."""
    per_doc = df.groupby("doc_id")[col].mean().to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(per_doc, (N_BOOT, len(per_doc))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pct(x): return f"{100 * x:.1f}%"


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown()


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def degradation_chart(df: pd.DataFrame, metric: str, ylabel: str, path: Path, higher_better: bool) -> None:
    engines = [e for e in df.engine.cat.categories if RUNS_ON[e] == "cloud" or e in CHART_DEVICE]
    clean = df[df.degradation == "clean"].groupby("engine", observed=True)[metric].mean()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, kind in zip(axes, DEGRADATIONS):
        sub = df[df.degradation == kind].groupby(["engine", "level"], observed=True)[metric].mean()
        device = [e for e in CHART_DEVICE if e in engines]
        for e in engines:
            ys = [clean.get(e, np.nan)] + [sub.get((e, l), np.nan) for l in (1, 2, 3)]
            if RUNS_ON[e] == "device":
                i = device.index(e)   # validated categorical slots, fixed order (max 3 all-pairs)
                style_kw = dict(color=PALETTE[i], marker=MARKERS[i], linestyle="-")
            else:                     # cloud = reference line in ink, dashed (no 4th hue passes all-pairs)
                style_kw = dict(color=INK, marker="D", linestyle="--")
            ax.plot([0, 1, 2, 3], np.array(ys) * 100, markersize=7, linewidth=2, label=e,
                    markeredgecolor="white", markeredgewidth=1.2, **style_kw)
        ax.set_xticks([0, 1, 2, 3], ["clean"] + [f"{LEVELS[kind][l]:g}" for l in (1, 2, 3)])
        ax.set_title(f"{kind} ({UNITS[kind]})", color=INK, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel(ylabel, color=INK2)
    if higher_better:
        axes[0].set_ylim(0, 102)
    else:
        axes[0].set_ylim(bottom=0)
    axes[-1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    df = load()
    errors = df[df.get("error").notna()] if "error" in df else df.iloc[:0]
    df = df[df.get("error").isna()] if "error" in df else df
    env = json.loads((RESULTS / "environment.json").read_text())
    out = []
    w = out.append

    w("# Benchmark summary\n")
    w(f"Generated from `results/*.jsonl`. Hardware: {env['processor']} | {env['logical_cpus']} logical CPUs | "
      f"{env['ram_gb']} GB RAM | {env['platform']} | onnxruntime {env['onnxruntime']}.\n")
    w(f"Images scored: {len(df)} ({df.doc_id.nunique()} documents x up to "
      f"{df.groupby('doc_id').image.nunique().max()} variants). Failed runs: {len(errors)}.\n")
    w("CER/WER: edit distance over the whole page (lower is better). Word F1 ignores word order. "
      "Field accuracy: share of key values (amounts, IDs, dates, names, contacts) reproduced exactly. "
      "95% confidence intervals bootstrap over documents.\n")

    # 1. Headline: clean documents
    clean = df[df.degradation == "clean"]
    rows = {}
    for e, g in clean.groupby("engine", observed=True):
        lo, hi = boot_ci(g, "cer"); flo, fhi = boot_ci(g, "field_acc")
        rows[e] = {"CER": f"{pct(g.cer.mean())} [{pct(lo)}-{pct(hi)}]", "WER": pct(g.wer.mean()),
                   "Word F1": pct(g.word_f1.mean()),
                   "Field acc.": f"{pct(g.field_acc.mean())} [{pct(flo)}-{pct(fhi)}]",
                   "Median latency": f"{g.latency_s.median():.2f}s", "p95 latency": f"{g.latency_s.quantile(.95):.2f}s"}
    w("## 1. Clean documents\n")
    w(md_table(pd.DataFrame(rows).T) + "\n")

    # 2. By document type (clean)
    w("## 2. Clean documents by type\n")
    t = clean.pivot_table(index="doc_type", columns="engine", values=["cer", "field_acc"], aggfunc="mean", observed=True)
    w("**CER**\n\n" + md_table(t["cer"].map(pct)) + "\n")
    w("**Field accuracy**\n\n" + md_table(t["field_acc"].map(pct)) + "\n")

    # 3. Field accuracy by field category (clean)
    w("## 3. Field accuracy by field category (clean)\n")
    recs = [{"engine": r.engine, "category": field_category(k), "hit": ok}
            for r in clean.itertuples() for k, ok in r.field_hits.items()]
    fc = pd.DataFrame(recs).pivot_table(index="category", columns="engine", values="hit", aggfunc="mean", observed=True)
    fc = fc[[e for e in df.engine.cat.categories if e in fc.columns]]
    w(md_table(fc.map(pct)) + "\n")

    # 4. Robustness
    w("## 4. Robustness to degradation (all document types)\n")
    for metric, label in (("cer", "CER"), ("field_acc", "Field accuracy"), ("word_f1", "Word F1 (order ignored)")):
        t = df[df.degradation != "clean"].pivot_table(index=["degradation", "level"], columns="engine",
                                                       values=metric, aggfunc="mean", observed=True)
        t.index = [f"{d} L{l} ({LEVELS[d][l]:g} {UNITS[d]})" for d, l in t.index]
        cl = clean.groupby("engine", observed=True)[metric].mean().rename("clean").to_frame().T
        w(f"**{label}**\n\n" + md_table(pd.concat([cl, t]).map(pct)) + "\n")

    # 5. Latency by input size
    w("## 5. Latency (seconds per page, after warm-up)\n")
    lat = df.pivot_table(index="degradation", columns="engine", values="latency_s", aggfunc="median", observed=True)
    w("Median per degradation (low-res images are smaller, skewed images larger):\n\n" + md_table(lat.round(2)) + "\n")
    info = {e: json.loads((RESULTS / f"{e}.info.json").read_text()) for e in df.engine.cat.categories
            if (RESULTS / f"{e}.info.json").exists()}
    w("Model load (cold start): " + ", ".join(f"{e} {i['load_time_s']:.2f}s" for e, i in info.items()) + "\n")

    cloud = [e for e in df.engine.cat.categories if RUNS_ON[e] == "cloud"]
    if cloud:
        w("## 6. Cloud usage\n")
        rows = {}
        for e in cloud:
            g = df[df.engine == e]
            m = pd.DataFrame(list(g.meta))
            rows[e] = {"pages": len(g), "input tokens/page": round(m.input_tokens.mean()),
                       "output tokens/page": round(m.output_tokens.mean()),
                       "thinking tokens (total)": int(m.thinking_tokens.fillna(0).sum()),
                       "total input tokens": int(m.input_tokens.sum()), "total output tokens": int(m.output_tokens.sum()),
                       "upload KB/page": round(m.upload_bytes.mean() / 1024),
                       "pages needing retry": int((m.retries > 0).sum()),
                       "latency min / median / p95 / max (s)":
                           f"{g.latency_s.min():.1f} / {g.latency_s.median():.1f} / "
                           f"{g.latency_s.quantile(.95):.1f} / {g.latency_s.max():.1f}",
                       "cleanup changed output": f"{m.raw_changed_by_cleanup.mean():.0%}"}
        w(md_table(pd.DataFrame(rows)) + "\n")
        w("Cost = input tokens x input price + output tokens x output price "
          "(take prices from Google's current Gemini API pricing page).\n")

    if len(errors):
        w("## Failed runs\n")
        w(md_table(errors[["engine", "image", "error"]].set_index("image")) + "\n")

    degradation_chart(df, "cer", "Character error rate (%)", RESULTS / "fig_cer_by_degradation.png", False)
    degradation_chart(df, "field_acc", "Key fields read exactly (%)", RESULTS / "fig_fields_by_degradation.png", True)
    w("## Charts\n\n![CER by degradation](fig_cer_by_degradation.png)\n\n"
      "![Field accuracy by degradation](fig_fields_by_degradation.png)\n")

    (RESULTS / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
