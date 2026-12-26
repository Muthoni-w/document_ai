// PP-OCRv5 pipeline in plain JavaScript: a port of RapidOCR's (Python) pre/post-processing,
// so the phone runs the same models with the same settings as the laptop benchmark.
// Shared by the browser demo (onnxruntime-web) and the laptop check (onnxruntime-node).
//
// Images are {data: RGBA Uint8ClampedArray|Uint8Array, width, height}.
// Like RapidOCR (OpenCV), tensors are fed in BGR channel order.
// Deliberate differences from the Python pipeline (measured by test/compare.mjs):
//   - no 180-degree text-orientation classifier (rare for upright photos);
//   - bilinear instead of bicubic sampling when cropping text lines.

export const CONFIG = {
  maxSide: 2000, minSide: 30,          // Global: reduce_max_side / increase_min_side
  detLimit: 736,                        // Det: limit_type "min"
  thresh: 0.3, boxThresh: 0.5, unclipRatio: 1.6, maxCandidates: 1000, minSize: 3,
  recH: 48, recW: 320, recBatch: 6,     // Rec: rec_img_shape [3,48,320], rec_batch_num
  textScore: 0.5,                       // Global: drop lines with lower confidence
};

// Python's round(): halves go to the even neighbour.
const pyRound = (x) => {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

// ---------- image helpers ----------

// Bilinear resize with OpenCV's pixel-centre convention (cv2.INTER_LINEAR, no antialiasing).
export function resize(img, nw, nh) {
  const { data, width: w, height: h } = img, out = new Uint8ClampedArray(nw * nh * 4);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    let fy = (y + 0.5) * sy - 0.5; if (fy < 0) fy = 0;
    const y0 = Math.min(Math.floor(fy), h - 1), y1 = Math.min(y0 + 1, h - 1), wy = fy - y0;
    for (let x = 0; x < nw; x++) {
      let fx = (x + 0.5) * sx - 0.5; if (fx < 0) fx = 0;
      const x0 = Math.min(Math.floor(fx), w - 1), x1 = Math.min(x0 + 1, w - 1), wx = fx - x0;
      const a = (y0 * w + x0) * 4, b = (y0 * w + x1) * 4, c = (y1 * w + x0) * 4, d = (y1 * w + x1) * 4;
      const o = (y * nw + x) * 4;
      for (let k = 0; k < 3; k++) {
        out[o + k] = (data[a + k] * (1 - wx) + data[b + k] * wx) * (1 - wy) + (data[c + k] * (1 - wx) + data[d + k] * wx) * wy;
      }
      out[o + 3] = 255;
    }
  }
  return { data: out, width: nw, height: nh };
}

// Sample a (possibly rotated) rectangle [tl,tr,br,bl] into a cw x ch image, border replicated.
function cropQuad(img, [tl, tr, , bl], cw, ch) {
  const { data, width: w, height: h } = img, out = new Uint8ClampedArray(cw * ch * 4);
  const ux = (tr[0] - tl[0]) / cw, uy = (tr[1] - tl[1]) / cw, vx = (bl[0] - tl[0]) / ch, vy = (bl[1] - tl[1]) / ch;
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const fx = Math.min(Math.max(tl[0] + x * ux + y * vx, 0), w - 1);
      const fy = Math.min(Math.max(tl[1] + x * uy + y * vy, 0), h - 1);
      const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
      const wx = fx - x0, wy = fy - y0, o = (y * cw + x) * 4;
      const a = (y0 * w + x0) * 4, b = (y0 * w + x1) * 4, c = (y1 * w + x0) * 4, d = (y1 * w + x1) * 4;
      for (let k = 0; k < 3; k++) {
        out[o + k] = (data[a + k] * (1 - wx) + data[b + k] * wx) * (1 - wy) + (data[c + k] * (1 - wx) + data[d + k] * wx) * wy;
      }
      out[o + 3] = 255;
    }
  }
  return { data: out, width: cw, height: ch };
}

// np.rot90: rotate 90 degrees counter-clockwise.
function rot90(img) {
  const { data, width: w, height: h } = img, out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const o = ((w - 1 - x) * h + y) * 4, i = (y * w + x) * 4;
    out[o] = data[i]; out[o + 1] = data[i + 1]; out[o + 2] = data[i + 2]; out[o + 3] = 255;
  }
  return { data: out, width: h, height: w };
}

// Write img (BGR, normalised to [-1,1]) into a CHW float tensor of width padW at offset.
function fillCHW(img, buf, offset, padH, padW) {
  const { data, width: w, height: h } = img, plane = padH * padW;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4, p = offset + y * padW + x;
    buf[p] = data[i + 2] / 127.5 - 1;              // B
    buf[p + plane] = data[i + 1] / 127.5 - 1;      // G
    buf[p + 2 * plane] = data[i] / 127.5 - 1;      // R
  }
}

// ---------- geometry ----------

function convexHull(pts) {             // Andrew's monotone chain; pts: [[x,y],...]
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const p of pts) { while (lo.length >= 2 && cross(lo.at(-2), lo.at(-1), p) <= 0) lo.pop(); lo.push(p); }
  for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (up.length >= 2 && cross(up.at(-2), up.at(-1), p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

// Minimum-area rotated rectangle (like cv2.minAreaRect): {c:[x,y], u:[ux,uy], w, h}.
function minAreaRect(hull) {
  if (hull.length === 1) return { c: hull[0], u: [1, 0], w: 0, h: 0 };
  let best = null;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]); if (!len) continue;
    const ux = (b[0] - a[0]) / len, uy = (b[1] - a[1]) / len;
    let mnu = Infinity, mxu = -Infinity, mnv = Infinity, mxv = -Infinity;
    for (const p of hull) {
      const pu = p[0] * ux + p[1] * uy, pv = -p[0] * uy + p[1] * ux;
      if (pu < mnu) mnu = pu; if (pu > mxu) mxu = pu; if (pv < mnv) mnv = pv; if (pv > mxv) mxv = pv;
    }
    const area = (mxu - mnu) * (mxv - mnv);
    if (!best || area < best.area) {
      const cu = (mnu + mxu) / 2, cv = (mnv + mxv) / 2;
      best = { area, c: [cu * ux - cv * uy, cu * uy + cv * ux], u: [ux, uy], w: mxu - mnu, h: mxv - mnv };
    }
  }
  return best;
}

function rectCorners({ c, u, w, h }) {
  const [ux, uy] = u, vx = -uy, vy = ux, hw = w / 2, hh = h / 2;
  return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(([a, b]) => [c[0] + a * ux + b * vx, c[1] + a * uy + b * vy]);
}

// imutils order_points_clockwise -> [tl, tr, br, bl]
function orderClockwise(pts) {
  const xs = [...pts].sort((a, b) => a[0] - b[0]);
  const [tl, bl] = xs.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const [tr, br] = xs.slice(2).sort((a, b) => a[1] - b[1]);
  return [tl, tr, br, bl];
}

const inConvex = (poly, x, y) => {     // inclusive point-in-convex-polygon (either winding)
  let sign = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const cr = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    if (Math.abs(cr) < 1e-9) continue;
    const s = Math.sign(cr); if (!sign) sign = s; else if (s !== sign) return false;
  }
  return true;
};

// ---------- detection (DBNet) ----------

export async function detect(ort, session, img) {
  const { width: w, height: h } = img;
  let ratio = 1;
  if (Math.min(h, w) < CONFIG.detLimit) ratio = CONFIG.detLimit / Math.min(h, w);
  const rh = pyRound(Math.trunc(h * ratio) / 32) * 32, rw = pyRound(Math.trunc(w * ratio) / 32) * 32;
  const small = resize(img, rw, rh);
  const buf = new Float32Array(3 * rh * rw);
  fillCHW(small, buf, 0, rh, rw);
  const feeds = { [session.inputNames[0]]: new ort.Tensor("float32", buf, [1, 3, rh, rw]) };
  const out = (await session.run(feeds))[session.outputNames[0]];
  const [, , H, W] = out.dims, pred = out.data;
  return boxesFromMap(pred, W, H, w, h);
}

function boxesFromMap(pred, W, H, destW, destH) {
  // threshold + 2x2 dilation (cv2.dilate, anchor at kernel centre -> offsets {-1,0})
  const seg = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) seg[i] = pred[i] > CONFIG.thresh ? 1 : 0;
  const mask = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const y0 = Math.max(y - 1, 0), x0 = Math.max(x - 1, 0);
    mask[y * W + x] = seg[y * W + x] | seg[y * W + x0] | seg[y0 * W + x] | seg[y0 * W + x0];
  }
  // 8-connected components (findContours treats blobs as 8-connected); keep per-row extremes for the hull
  const label = new Int32Array(W * H), boxes = [];
  const stack = [];
  let n = 0;
  for (let s = 0; s < W * H && n < CONFIG.maxCandidates; s++) {
    if (!mask[s] || label[s]) continue;
    n++; label[s] = n; stack.push(s);
    const rows = new Map();
    while (stack.length) {
      const p = stack.pop(), py = (p / W) | 0, px = p - py * W;
      const r = rows.get(py); if (!r) rows.set(py, [px, px]); else { if (px < r[0]) r[0] = px; if (px > r[1]) r[1] = px; }
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const qy = py + dy, qx = px + dx;
        if (qy < 0 || qy >= H || qx < 0 || qx >= W) continue;
        const q = qy * W + qx;
        if (mask[q] && !label[q]) { label[q] = n; stack.push(q); }
      }
    }
    const pts = [];
    for (const [y, [a, b]] of rows) { pts.push([a, y]); if (b !== a) pts.push([b, y]); }
    const rect = minAreaRect(convexHull(pts));
    if (Math.min(rect.w, rect.h) < CONFIG.minSize) continue;
    const corners = rectCorners(rect);
    if (scoreBox(pred, W, H, corners) < CONFIG.boxThresh) continue;
    // unclip: offsetting a rectangle by d with round joins -> its min-area rect grows by d on each side
    const d = (rect.w * rect.h * CONFIG.unclipRatio) / (2 * (rect.w + rect.h));
    const big = { ...rect, w: rect.w + 2 * d, h: rect.h + 2 * d };
    if (Math.min(big.w, big.h) < CONFIG.minSize + 2) continue;
    const box = rectCorners(big).map(([x, y]) => [
      Math.min(Math.max(Math.round((x / W) * destW), 0), destW),
      Math.min(Math.max(Math.round((y / H) * destH), 0), destH)]);
    // filter_tag_det_res
    const o = orderClockwise(box).map(([x, y]) => [Math.trunc(Math.min(Math.max(x, 0), destW - 1)), Math.trunc(Math.min(Math.max(y, 0), destH - 1))]);
    const bw = Math.trunc(Math.hypot(o[0][0] - o[1][0], o[0][1] - o[1][1]));
    const bh = Math.trunc(Math.hypot(o[0][0] - o[3][0], o[0][1] - o[3][1]));
    if (bw <= 3 || bh <= 3) continue;
    boxes.push(o);
  }
  return boxes;
}

function scoreBox(pred, W, H, poly) {   // box_score_fast: mean probability inside the box
  const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
  const x0 = Math.max(Math.floor(Math.min(...xs)), 0), x1 = Math.min(Math.ceil(Math.max(...xs)), W - 1);
  const y0 = Math.max(Math.floor(Math.min(...ys)), 0), y1 = Math.min(Math.ceil(Math.max(...ys)), H - 1);
  let sum = 0, cnt = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    if (inConvex(poly, x, y)) { sum += pred[y * W + x]; cnt++; }
  }
  return cnt ? sum / cnt : 0;
}

// ---------- recognition (CTC) ----------

function cropLine(img, box) {
  const [tl, tr, br, bl] = box;
  const cw = Math.trunc(Math.max(Math.hypot(tl[0] - tr[0], tl[1] - tr[1]), Math.hypot(br[0] - bl[0], br[1] - bl[1])));
  const ch = Math.trunc(Math.max(Math.hypot(tl[0] - bl[0], tl[1] - bl[1]), Math.hypot(tr[0] - br[0], tr[1] - br[1])));
  let crop = cropQuad(img, box, Math.max(cw, 1), Math.max(ch, 1));
  if (crop.height / crop.width >= 1.5) crop = rot90(crop);
  return crop;
}

export async function recognize(ort, session, crops, chars) {
  const H = CONFIG.recH, results = new Array(crops.length);
  const order = crops.map((c, i) => [c.width / c.height, i]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  for (let b = 0; b < order.length; b += CONFIG.recBatch) {
    const idx = order.slice(b, b + CONFIG.recBatch);
    const maxRatio = Math.max(CONFIG.recW / H, ...idx.map((i) => crops[i].width / crops[i].height));
    const W = Math.trunc(H * maxRatio);
    const buf = new Float32Array(idx.length * 3 * H * W);          // zero padding = normalised 0
    idx.forEach((i, k) => {
      const c = crops[i], rw = Math.min(W, Math.ceil(H * (c.width / c.height)));
      fillCHW(resize(c, rw, H), buf, k * 3 * H * W, H, W);
    });
    const feeds = { [session.inputNames[0]]: new ort.Tensor("float32", buf, [idx.length, 3, H, W]) };
    const out = (await session.run(feeds))[session.outputNames[0]];
    const [, T, C] = out.dims, p = out.data;
    idx.forEach((i, k) => {
      let text = "", confSum = 0, nSel = 0, prev = -1;
      for (let t = 0; t < T; t++) {
        let best = 0, bp = -1;
        const base = (k * T + t) * C;
        for (let c = 0; c < C; c++) if (p[base + c] > bp) { bp = p[base + c]; best = c; }
        if (best !== prev && best !== 0) { text += chars[best]; confSum += bp; nSel++; }
        prev = best;
      }
      results[i] = { text, score: nSel ? confSum / nSel : 0 };
    });
  }
  return results;
}

// ---------- reading order (same rule as docai/engines/base.py: group_into_lines) ----------

export function groupIntoLines(items, overlap = 0.5) {
  const yr = (it) => [Math.min(...it.box.map((p) => p[1])), Math.max(...it.box.map((p) => p[1]))];
  const xmin = (it) => Math.min(...it.box.map((p) => p[0]));
  const rows = [];
  for (const it of [...items].sort((a, b) => (yr(a)[0] + yr(a)[1]) - (yr(b)[0] + yr(b)[1]))) {
    const [top, bot] = yr(it), last = rows.at(-1);
    if (last) {
      const rt = Math.min(...last.map((i) => yr(i)[0])), rb = Math.max(...last.map((i) => yr(i)[1]));
      const inter = Math.min(bot, rb) - Math.max(top, rt);
      if (inter > overlap * Math.min(bot - top, rb - rt)) { last.push(it); continue; }
    }
    rows.push([it]);
  }
  return rows.map((r) => {
    r.sort((a, b) => xmin(a) - xmin(b));
    return { text: r.map((i) => i.text).join(" "), score: r.reduce((s, i) => s + i.score, 0) / r.length };
  });
}

// ---------- full pipeline ----------

export async function runOCR(ort, det, rec, chars, input) {
  const t0 = performance.now();
  let img = input;
  const { width: w, height: h } = img;
  if (Math.max(w, h) > CONFIG.maxSide) {                         // reduce_max_side
    const r = CONFIG.maxSide / Math.max(w, h);
    img = resize(img, pyRound(Math.trunc(w * r) / 32) * 32, pyRound(Math.trunc(h * r) / 32) * 32);
  } else if (Math.min(w, h) < CONFIG.minSide) {                  // increase_min_side
    const r = CONFIG.minSide / Math.min(w, h);
    img = resize(img, pyRound(Math.trunc(w * r) / 32) * 32, pyRound(Math.trunc(h * r) / 32) * 32);
  }
  const boxes = await detect(ort, det, img);
  const t1 = performance.now();
  const recs = boxes.length ? await recognize(ort, rec, boxes.map((b) => cropLine(img, b)), chars) : [];
  const t2 = performance.now();
  const segments = boxes.map((box, i) => ({ box, ...recs[i] })).filter((s) => s.score >= CONFIG.textScore);
  const lines = groupIntoLines(segments);
  return { lines, text: lines.map((l) => l.text).join("\n"), segments: segments.length,
           boxes: segments, size: [img.width, img.height],   // box coordinates are in this (resized) image
           ms: { detect: t1 - t0, recognise: t2 - t1, total: performance.now() - t0 } };
}

// Character list as RapidOCR builds it: blank + dictionary + space.
export const buildChars = (dict) => ["blank", ...dict, " "];
