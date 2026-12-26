// Check that the JavaScript port (web/ocr.js) reproduces the Python rapidocr-v5 results.
//
//   cd web && node test/compare.mjs            # 26 sample images
//   cd web && node test/compare.mjs --all      # all 390 benchmark images
//
// For each image it reports CER of the JS output against (a) the Python output and
// (b) the ground truth, plus key-field accuracy, so any accuracy cost of the port is measured.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ort from "onnxruntime-node";
import { PNG } from "pngjs";
import { runOCR, buildChars } from "../ocr.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const norm = (s) => s.replace(/\s+/g, " ").trim();

function levenshtein(a, b) {
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[b.length];
}
const cer = (pred, ref) => levenshtein(norm(pred), norm(ref)) / Math.max(norm(ref).length, 1);

function loadPng(file) {
  const png = PNG.sync.read(fs.readFileSync(file));   // pngjs always returns RGBA
  return { data: png.data, width: png.width, height: png.height };
}

const py = fs.readFileSync(path.join(root, "results/rapidocr-v5.jsonl"), "utf8").trim().split("\n").map(JSON.parse);
let sample = py;
if (!process.argv.includes("--all")) {
  // 2 documents per type: clean + the hardest level of each degradation (+ blur L1)
  const keep = (r) => ["letter_000", "letter_004", "form_000", "form_008", "invoice_000", "invoice_005"].includes(r.doc_id)
    && (r.degradation === "clean" || r.level === 3 || (r.degradation === "blur" && r.level === 1));
  sample = py.filter(keep);
}

const det = await ort.InferenceSession.create(path.join(here, "../models/v5/det.onnx"));
const rec = await ort.InferenceSession.create(path.join(here, "../models/v5/rec.onnx"));
const chars = buildChars(JSON.parse(fs.readFileSync(path.join(here, "../models/v5/dict.json"), "utf8")));

const rows = [];
for (const r of sample) {
  const gt = JSON.parse(fs.readFileSync(path.join(root, "data/bench/gt", `${r.doc_id}.json`), "utf8"));
  const res = await runOCR(ort, det, rec, chars, loadPng(path.join(root, "data/bench", r.image)));
  const fields = Object.values(gt.fields);
  const fieldAcc = fields.filter((v) => norm(res.text).includes(norm(v))).length / fields.length;
  const row = {
    image: path.basename(r.image), vsPython: cer(res.text, r.pred), jsCER: cer(res.text, gt.lines.join("\n")),
    pyCER: r.cer, jsFields: fieldAcc, pyFields: r.field_acc, ms: res.ms.total,
  };
  rows.push(row);
  console.log(`${row.image.padEnd(28)} JS-vs-Python ${(100 * row.vsPython).toFixed(1).padStart(5)}% | CER JS ${(100 * row.jsCER).toFixed(1).padStart(5)}% Py ${(100 * row.pyCER).toFixed(1).padStart(5)}% | fields JS ${(100 * row.jsFields).toFixed(0).padStart(3)}% Py ${(100 * row.pyFields).toFixed(0).padStart(3)}% | ${(row.ms / 1000).toFixed(2)}s`);
}
const mean = (k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
const identical = rows.filter((r) => r.vsPython === 0).length;
console.log(`\n${rows.length} images | identical to Python: ${identical} | mean JS-vs-Python difference ${(100 * mean("vsPython")).toFixed(2)}%`);
console.log(`mean CER  JS ${(100 * mean("jsCER")).toFixed(2)}%  Python ${(100 * mean("pyCER")).toFixed(2)}%`);
console.log(`mean key-field accuracy  JS ${(100 * mean("jsFields")).toFixed(1)}%  Python ${(100 * mean("pyFields")).toFixed(1)}%`);
console.log(`mean time per page (Node, laptop) ${(mean("ms") / 1000).toFixed(2)}s`);
