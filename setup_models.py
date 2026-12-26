"""Download and place the model files that are not stored in git (~60 MB).

    python setup_models.py

Every file is checked against a pinned SHA-256; files already present and correct are skipped.
Run it after `pip install -r requirements.txt` (the PP-OCRv4 models come from the rapidocr package).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MS = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist"   # must match web/vendor/ort.wasm.bundle.min.mjs

DOWNLOADS = {  # destination -> (url, sha256)
    "models/en_PP-OCRv4_rec_mobile.onnx": (f"{MS}/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx",
                                           "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318"),
    "models/ch_PP-OCRv5_det_mobile.onnx": (f"{MS}/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
                                           "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
    "models/en_PP-OCRv5_rec_mobile.onnx": (f"{MS}/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx",
                                           "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"),
    "web/vendor/ort-wasm-simd-threaded.wasm": (f"{ORT}/ort-wasm-simd-threaded.wasm",
                                               "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d"),
}

V4 = "rapidocr_onnxruntime/models"   # bundled with the rapidocr-onnxruntime pip package
COPIES = {  # phone-demo file -> (source, sha256)
    "web/models/v5/det.onnx": ("models/ch_PP-OCRv5_det_mobile.onnx", DOWNLOADS["models/ch_PP-OCRv5_det_mobile.onnx"][1]),
    "web/models/v5/rec.onnx": ("models/en_PP-OCRv5_rec_mobile.onnx", DOWNLOADS["models/en_PP-OCRv5_rec_mobile.onnx"][1]),
    "web/models/v4-en/rec.onnx": ("models/en_PP-OCRv4_rec_mobile.onnx", DOWNLOADS["models/en_PP-OCRv4_rec_mobile.onnx"][1]),
    "web/models/v4/det.onnx": (f"{V4}/ch_PP-OCRv4_det_infer.onnx",
                               "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
    "web/models/v4/rec.onnx": (f"{V4}/ch_PP-OCRv4_rec_infer.onnx",
                               "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ok(path: Path, digest: str) -> bool:
    return path.exists() and sha256(path) == digest


def resolve(src: str) -> Path:
    if src.startswith(V4):
        import rapidocr_onnxruntime   # noqa: PLC0415  (only needed for the v4 copies)
        return Path(rapidocr_onnxruntime.__file__).parent / src.removeprefix("rapidocr_onnxruntime/")
    return ROOT / src


def main() -> int:
    failed = False
    for dest, (url, digest) in DOWNLOADS.items():
        path = ROOT / dest
        if ok(path, digest):
            print(f"ok          {dest}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {dest} ...", end=" ", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != digest:
            tmp.unlink()
            print("CHECKSUM MISMATCH, file discarded")
            failed = True
            continue
        tmp.replace(path)
        print(f"{path.stat().st_size / 1e6:.1f} MB")

    for dest, (src, digest) in COPIES.items():
        path = ROOT / dest
        if ok(path, digest):
            print(f"ok          {dest}")
            continue
        source = resolve(src)
        if not ok(source, digest):
            print(f"MISSING     {dest} (source {src} absent or changed)")
            failed = True
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        print(f"copied      {dest}")

    print("\nSome files could not be set up (see above)." if failed else "\nAll model files are in place.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
