# On-device vs cloud OCR for sensitive documents

A benchmark comparing on-device OCR (PaddleOCR PP-OCRv4/v5 on ONNX Runtime) with a cloud model (Gemini), plus a phone demo that reads documents entirely in the browser, offline.

**Read the write-up: [CASE_STUDY.md](CASE_STUDY.md)**

| Key fields read exactly | Best on-device | Cloud (Gemini 3.1 Flash Lite) |
|---|---|---|
| Clean pages | 96.2% | 100% |
| Heavy blur / lowest resolution | 86% / 77% | 99% / 99% |
| Data leaving the device | none | ~1.2 MB per page |

## Setup

Needs Python 3.12. Node.js is only needed for the JavaScript tests.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py          # downloads ~35 MB of models and runtime, checksum-verified
```

## Try it

```bash
python -m docai engines                                   # list configured engines
python -m docai process samples/smoke_test.png --engine rapidocr-v5-nocls
```

Cloud engines refuse to run unless you pass `--allow-cloud`, so a document can't be uploaded by accident.

## Reproduce the benchmark

```bash
python bench/make_dataset.py                              # 390 test images -> data/bench
python bench/run.py --engines rapidocr,rapidocr-en,rapidocr-v5,rapidocr-v5-nocls
python bench/report.py                                    # -> results/summary.md + charts
python docs/make_figures.py                               # case-study figures -> docs/img
```

Runs can be resumed: images already scored are skipped. The scored results used in the case study are committed in `results/`.

**Optional, cloud engine:** copy `.env.example` to `.env`, add a Gemini API key, then run:

```bash
python bench/run.py --engines gemini-3.1-flash-lite --allow-cloud
```

This sends only the generated test images (fake data). The full set is about 450k input and 100k output tokens.

## Phone demo

```bash
python web/serve.py
```

1. Open the printed `http://<laptop-ip>:8000` address in Chrome on a phone on the same Wi-Fi. Allow Python through the firewall if asked.
2. Wait for "ready". The page downloads about 27 MB once.
3. Turn on airplane mode, take a photo, and read the result. "Requests since model loaded" stays at 0.

The menu switches between the three on-device models. To check the JavaScript pipeline against the Python results (after `bench/make_dataset.py`): `cd web && npm install && npm run compare`.

## Add a model

Add a section to [engines.toml](engines.toml): an existing class with new settings, or a new `OCREngine` subclass in `docai/engines/`. Then run `bench/run.py --engines <name>` and `bench/report.py`; the new engine appears in the report automatically.

## Layout

```
docai/          engines (common interface), metrics, CLI
bench/          dataset generator, benchmark runner, report
results/        scored results + summary.md
web/            phone demo (index.html, ocr.js pipeline, worker), local server, JS tests
docs/           case-study figures
engines.toml    engine registry
```

