"""Build the case-study figures in docs/img/ from results/ and data/.

    python docs/make_figures.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docai.engines import get_engine  # noqa: E402

OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
NAMES = {  # engine id -> name used in the case study
    "rapidocr": "PP-OCRv4 (default model)", "rapidocr-en": "PP-OCRv4 + English recogniser",
    "rapidocr-v5": "PP-OCRv5", "rapidocr-v5-nocls": "PP-OCRv5, no orientation step",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite (cloud)",
}


def load() -> pd.DataFrame:
    rows = []
    for e in NAMES:
        rows += [json.loads(l) for l in open(ROOT / "results" / f"{e}.jsonl")]
    return pd.DataFrame(rows)


def clean_fields_chart(df: pd.DataFrame) -> None:
    clean = df[df.degradation == "clean"].groupby("engine").field_acc.mean().reindex(list(NAMES)) * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(clean))[::-1]
    colors = [INK if "gemini" in e else BLUE for e in clean.index]
    ax.barh(y, clean.values, height=0.55, color=colors)
    for yi, v in zip(y, clean.values):
        ax.text(v - 1, yi, f"{v:.1f}%", va="center", ha="right", color="white", fontsize=10, fontweight="bold")
    ax.set_yticks(y, [NAMES[e] for e in clean.index], color=INK, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Key fields read exactly, clean pages (%)", color=INK2)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)
    fig.tight_layout(); fig.savefig(OUT / "clean_fields.png", dpi=150, facecolor="white"); plt.close(fig)


def find_box(image: Path, starts: tuple[str, ...]) -> tuple[int, int, int, int]:
    """Locate text lines on a clean page with the on-device engine; return their union bbox."""
    eng = get_engine("rapidocr-v5-nocls")
    res = eng.predict(np.array(Image.open(image).convert("RGB")))
    pts = [p for l in res.lines if l.text.startswith(starts) for p in l.box]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def error_examples(df: pd.DataFrame) -> None:
    f = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    fb = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    W = 1100
    panels = []

    # (a) the orientation classifier silently drops a paragraph
    img = ROOT / "data/bench/images/letter_004__clean_0.png"
    x0, y0, x1, y1 = find_box(img, ("If you have any", "824 or by"))
    crop = Image.open(img).convert("RGB").crop((x0 - 10, y0 - 10, x1 + 10, y1 + 3))
    with_cls = next(json.loads(l) for l in open(ROOT / "results/rapidocr-v5.jsonl") if "letter_004__clean_0" in l)
    lost = "If you have any questions" not in with_cls["pred"]
    panels.append((crop, "A  Default orientation step deletes correct lines",
                   [("With it:", "both lines are missing from the output, with no warning" if lost else "lines present"),
                    ("Without it:", "both lines read exactly; phone number and email recovered")]))

    # (b) the cloud model's confident, plausible substitution
    img = ROOT / "data/bench/images/form_001__blur_3.png"
    x0, y0, x1, y1 = find_box(ROOT / "data/bench/images/form_001__clean_0.png", ("Kin phone",))
    crop = Image.open(img).convert("RGB").crop((x0 - 10, y0 - 10, min(x1 + 10, x0 + 700), y1 + 10))
    g = next(json.loads(l) for l in open(ROOT / "results/gemini-3.1-flash-lite.jsonl") if "form_001__blur_3" in l)
    gt = json.load(open(ROOT / "data/bench/gt/form_001.json"))["fields"]["kin_phone"]
    said = next((l for l in g["pred"].split("\n") if l.startswith("Kin phone")), "")
    panels.append((crop, "B  Cloud model: a fluent, confident wrong number (heavy blur)",
                   [("Truth:", gt), ("Gemini:", said.replace("Kin phone:", "").strip() + "   (no confidence score)")]))

    blocks = []
    for crop, title, rows in panels:
        s = min(1, (W - 40) / crop.width)
        crop = crop.resize((int(crop.width * s), int(crop.height * s)))
        h = 50 + crop.height + 20 + 34 * len(rows) + 20
        b = Image.new("RGB", (W, h), "white"); d = ImageDraw.Draw(b)
        d.text((20, 14), title, font=fb, fill=INK)
        b.paste(crop, (20, 50)); d.rectangle((20, 50, 20 + crop.width, 50 + crop.height), outline=AXIS)
        for i, (k, v) in enumerate(rows):
            yy = 50 + crop.height + 20 + 34 * i
            d.text((20, yy), k, font=fb, fill=INK); d.text((150, yy), v, font=f, fill=INK)
        blocks.append(b)
    sheet = Image.new("RGB", (W, sum(b.height for b in blocks) + 10), "white")
    y = 0
    for b in blocks:
        sheet.paste(b, (0, y)); y += b.height + 10
    sheet.save(OUT / "error_examples.png")


def main() -> None:
    df = load()
    clean_fields_chart(df)
    error_examples(df)
    shutil.copy(ROOT / "results/fig_fields_by_degradation.png", OUT / "fields_by_degradation.png")
    shutil.copy(ROOT / "samples/preview_degradations.png", OUT / "test_data.png")
    # numbers quoted in the case study
    c = df[df.degradation == "clean"]
    print(c.pivot_table(index="doc_type", columns="engine", values="field_acc").round(3))
    print(df.groupby("engine").field_acc.mean().round(3))
    print(df[(df.level == 3)].pivot_table(index="degradation", columns="engine", values="field_acc").round(3))
    print(df[df.degradation == "skew"].pivot_table(index="level", columns="engine", values=["cer", "word_f1"]).round(3))
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
