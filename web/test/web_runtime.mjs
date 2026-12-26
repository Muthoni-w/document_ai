// Runs the browser build of ONNX Runtime (WebAssembly, 1 thread, as on the phone)
// with each model offered in the demo's menu, on the sample invoice.
//   cd web && node test/web_runtime.mjs
import fs from "node:fs";
import { PNG } from "pngjs";
import * as ort from "../vendor/ort.wasm.bundle.min.mjs";
import { runOCR, buildChars } from "../ocr.js";
ort.env.wasm.wasmBinary = fs.readFileSync("vendor/ort-wasm-simd-threaded.wasm").buffer;
ort.env.wasm.numThreads = 1;
const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
const MODELS = { "v5": ["v5", "v5"], "v4-en": ["v4", "v4-en"], "v4": ["v4", "v4"] };   // [det folder, rec folder]
const p = PNG.sync.read(fs.readFileSync("samples/invoice.png"));
const img = { data: p.data, width: p.width, height: p.height };
for (const [id, [d, r]] of Object.entries(MODELS)) {
  const det = await ort.InferenceSession.create(fs.readFileSync(`models/${d}/det.onnx`), opts);
  const rec = await ort.InferenceSession.create(fs.readFileSync(`models/${r}/rec.onnx`), opts);
  const chars = buildChars(JSON.parse(fs.readFileSync(`models/${r}/dict.json`, "utf8")));
  const res = await runOCR(ort, det, rec, chars, img);
  const lines = res.text.split("\n");
  console.log(`${id.padEnd(6)} ${lines.length} lines | detect ${(res.ms.detect / 1000).toFixed(1)}s, read ${(res.ms.recognise / 1000).toFixed(1)}s, total ${(res.ms.total / 1000).toFixed(1)}s`);
  console.log(`       "${lines.find((l) => l.startsWith("Total")) ?? "(no Total line)"}" | "${lines.at(-1)}"`);
}
