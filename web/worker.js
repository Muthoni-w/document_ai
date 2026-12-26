// Runs OCR off the main thread so the page stays responsive during the ~30 s of CPU work on a phone.
// Keeps one detector/recogniser pair per model, so switching back to a loaded model is instant.
import * as ort from "./vendor/ort.wasm.bundle.min.mjs";
import { runOCR, buildChars } from "./ocr.js";

const models = {};   // id -> {det, rec, chars}
const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      ort.env.wasm.wasmBinary = data.wasm;   // binary handed over: the runtime fetches nothing itself
      ort.env.wasm.numThreads = 1;            // threads need cross-origin isolation, unavailable here
      postMessage({ type: "ok" });
    } else if (data.type === "load") {
      models[data.id] = {
        det: await ort.InferenceSession.create(data.det, opts),
        rec: await ort.InferenceSession.create(data.rec, opts),
        chars: buildChars(data.dict),
      };
      postMessage({ type: "ok" });
    } else if (data.type === "run") {
      const m = models[data.id];
      const r = await runOCR(ort, m.det, m.rec, m.chars, data.img);
      postMessage({ type: "result", res: { lines: r.lines, text: r.text, size: r.size, ms: r.ms,
                                            boxes: r.boxes.map((b) => b.box) } });
    }
  } catch (e) {
    postMessage({ type: "error", message: e.message || String(e) });
  }
};
