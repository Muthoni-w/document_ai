# Reading sensitive documents without sending them anywhere

**On-device vs cloud OCR: a measured comparison, from benchmark to a working phone demo**

![The demo reading a document on an Android phone in airplane mode](docs/img/phone-demo.png)
<!-- Add your own screenshot here: the demo with green boxes over a document, airplane mode on, "Requests since model loaded: 0". -->

## Summary

I wanted to know whether OCR for sensitive documents (IDs, invoices, medical forms) can run entirely on the device, and what that costs compared with a cloud model. I built a small, modular benchmark, ran five engine configurations over 390 test images, and shipped the best on-device model to an Android phone, where it works offline.

- **On clean pages, on-device is close:** 96.2% of key fields read exactly, vs 100% for the cloud.
- **On poor images, the gap opens:** 77–86% vs about 99% under heavy blur and very low resolution.
- **On-device sends 0 bytes off the device.** The cloud needed about 1.2 MB per page, and its response time was less predictable.

## The question

Cloud OCR is accurate and easy to use, but every page leaves the device. For sensitive documents that is a real cost: compliance, trust, and dependence on a network and a vendor. I set two objectives:

1. **On-device accuracy:** how do current on-device models hold up across document types and image quality?
2. **On-device vs cloud:** how big is the gap, and where exactly does on-device fall short?

## Approach

**A small, modular core.** Every engine follows one interface (image in, text out) and is registered in one config file, so adding a model or a variant is a new config section, not new code. That made it cheap to test four on-device configurations against one cloud model.

```mermaid
flowchart LR
  D[Test documents<br/>+ known correct text] --> B[Benchmark runner]
  subgraph Engines [One interface, many engines]
    E1[PP-OCRv4 / v5<br/>ONNX Runtime, on-device]
    E2[Gemini<br/>cloud API]
  end
  B --> E1 & E2
  E1 & E2 --> S[Scoring<br/>character, word, key field]
  S --> R[Report + charts]
  E1 -. same model .-> P[Phone demo<br/>in the browser]
```

**Generated test documents.** I rendered 30 documents (letters, forms filled in with handwriting-style fonts, invoices with tables) from fake data, then damaged each with noise, blur, skew and low resolution at three levels: 390 images. Generated data gives exact correct text, lets me change one variable at a time, and is safe to send to a cloud API.

![One invoice under all 13 test conditions](docs/img/test_data.png)

**Metrics that answer different questions.**
- **Character error rate:** overall reading quality.
- **Word score that ignores order:** separates *misreading* from *mis-ordering*.
- **Key-field accuracy:** whether amounts, IDs, dates, names and contacts come out exactly right. That's what an extraction or redaction step depends on, so it's my headline metric.

**Engines:**
- **On-device:** PaddleOCR models (PP-OCRv4 and PP-OCRv5, about 12–16 MB) on ONNX Runtime, on a 16-thread laptop CPU.
- **Cloud:** Gemini 3.1 Flash Lite with a fixed plain-text transcription prompt, temperature 0 and minimal "thinking".

## Results

### 1. On-device: the model generation matters most

![Key-field accuracy on clean pages by engine](docs/img/clean_fields.png)

| Engine (clean pages) | Character errors | Key fields | Time per page |
|---|---|---|---|
| PP-OCRv4, default model | 5.3% | 85.8% | 2.3 s |
| PP-OCRv4 + English recogniser | 4.8% | 85.9% | 2.2 s |
| PP-OCRv5 | 1.4% | 94.8% | 2.0 s |
| **PP-OCRv5, no orientation step** | **0.2%** | **96.2%** | 2.2 s |
| Gemini 3.1 Flash Lite (cloud) | 0.0% | 100% | 2.7 s |

- **The generation matters more than a language-specific recogniser.** Moving from v4 to v5 added about 9 points on key fields; swapping v4's recogniser for an English one added almost nothing.
- **Handwriting-style forms are the hardest pages for on-device:** 89% of key fields, vs 100% for the cloud.

### 2. On-device vs cloud: close on clean pages, far apart on poor ones

![Key-field accuracy as image quality drops](docs/img/fields_by_degradation.png)

The cloud model stays at about 99–100% under every kind of damage. The best on-device engine holds up under noise and skew, about 96–97%, but falls to **86% under heavy blur and 77% at the lowest resolution**. Across all 390 images: **94.3% on-device vs 99.8% cloud.**

| | Best on-device | Cloud |
|---|---|---|
| Data leaving the device | **None** | ~1.2 MB per page |
| Median / slowest 5% / worst page | 2.2 s / 2.9 s / 3.7 s | 2.7 s / 4.3 s / 10.5 s |
| Reliability | Always available | 22 of 390 pages needed a retry |
| Cost per page | None | ~1,160 input + 250 output tokens |

On a fast connection the speeds are similar. But cloud time depends on the upload size (noisy pages, which compress badly, took 4.3 s), the network and the provider's load.

## What I learned

![Two failure modes](docs/img/error_examples.png)

**1. A default setting was silently deleting correct text (A).** PP-OCRv5 was dropping whole lines on clean pages, in 5 of 30 documents. I found the cause while porting the pipeline to the phone. The phone version was *more* accurate than the Python original, and the only real difference was a step I had left out: the default 180° orientation classifier, an older model that wrongly flipped some lines. Those lines were then read upside down, scored low confidence and were discarded without warning. Turning it off cut clean-page character errors from 1.4% to 0.2%. Defaults deserve the same scrutiny as models.

**2. One metric would have told the wrong story.** With skewed pages, character errors jumped to 14–43%, yet the order-independent word score stayed at 98.6% and key fields were unaffected. The models read the words correctly; my line-grouping step put them in the wrong order, because it assumes horizontal text. Without the second metric I would have blamed the models.

**3. Cloud errors are rarer but harder to catch (B).** On-device mistakes tend to be visible: garbled characters or missing spaces, with a confidence score attached. The cloud model's few mistakes were fluent and plausible (a phone number `492` read as `452`, a birth year `2003` read as `2002`), with no confidence score to flag them. For IDs and amounts, a confident wrong value can be worse than an obvious gap.

**4. Choosing a cloud model is an operational risk, not just an accuracy choice.** My first choice, Gemini 3.8 Flash, read every page perfectly but took a median of 86 s per page. The stable fallback, Gemini 2.5 Flash, was no longer available to new users. Model availability, speed and pricing can change under you; an on-device model changes only when you change it.

## Phone demo

The benchmark winner (PP-OCRv5, no orientation step) runs in Chrome on Android through ONNX Runtime Web, entirely on the phone. You take a photo; the page draws the detected lines, shows the text and the time taken, and counts network requests made since the model loaded. In airplane mode it still works, and the count stays at 0.

- **First load:** 27.5 MB, downloaded once. The runtime (14.8 MB) is bigger than the models it runs (12.7 MB).
- **Speed:** about 5.5 s per page single-threaded on the laptop, and **[add the time your phone shows]** on the phone. Threads aren't available to the page.
- **Fidelity:** I rewrote the Python pipeline in JavaScript and checked it against the Python results on 36 benchmark images before it reached the phone.
- **Model menu:** switches between the three on-device models, so they can be compared on the same photo.

It's a demonstration, not a phone benchmark: the accuracy numbers above come from the laptop.

## Recommendation

- **On-device by default for sensitive documents.** On reasonable photos it gets about 96% of key fields with no data leaving the device, no per-page cost and no dependence on a network or vendor.
- **Cloud where quality is poor and policy allows it.** It is far more robust to blur and low resolution, and to handwriting-style text.
- **A hybrid design fits the evidence:** process on the device first, and send a page to the cloud only when it's poor quality or the on-device confidence is low. Most pages never leave the device. Building and measuring that routing is the natural next step.

## Limitations and next steps

- **The test data is generated and digitally clean**, and the "handwriting" is a font. Real photos and real handwriting will be harder for every engine, so these numbers are an upper bound.
- **Next:**
  - a native Android app with Google ML Kit, to benchmark on the phone itself;
  - a deskew step to fix reading order on tilted pages;
  - real-world data (FUNSD forms, IAM handwriting);
  - the hybrid router.
- **Further out:** OCR is the ingestion step for retrieval-augmented generation (RAG). Measuring how OCR errors carry through to retrieval and answers would show whether on-device OCR is good enough for a fully private document assistant.

---

*Stack:* Python, ONNX Runtime (native and Web), PaddleOCR PP-OCRv4/v5 via RapidOCR, Gemini API, pandas, matplotlib, plain JavaScript. *Reproduce:* `bench/make_dataset.py`, `bench/run.py`, `bench/report.py`, `docs/make_figures.py`. Full results in `results/summary.md`.
