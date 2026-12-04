// Pure image-processing helpers. All work on flat typed arrays (row-major, W×H).

/** Bilinear resample of a single-channel float image. */
export function resample(src, sw, sh, W, H) {
  const out = new Float32Array(W * H);
  if (sw === W && sh === H) { out.set(src); return out; }
  const sx = sw / W, sy = sh / H;
  for (let y = 0; y < H; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    fy = fy < 0 ? 0 : fy > sh - 1 ? sh - 1 : fy;
    const y0 = fy | 0, y1 = Math.min(y0 + 1, sh - 1), ty = fy - y0;
    for (let x = 0; x < W; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      fx = fx < 0 ? 0 : fx > sw - 1 ? sw - 1 : fx;
      const x0 = fx | 0, x1 = Math.min(x0 + 1, sw - 1), tx = fx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1];
      const c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[y * W + x] = (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
    }
  }
  return out;
}

/** Nearest-neighbour resample (for label-like data). */
export function resampleNearest(src, sw, sh, W, H, Ctor = src.constructor) {
  const out = new Ctor(W * H);
  for (let y = 0; y < H; y++) {
    const yy = Math.min(sh - 1, Math.floor((y + 0.5) * sh / H)) * sw;
    for (let x = 0; x < W; x++) {
      out[y * W + x] = src[yy + Math.min(sw - 1, Math.floor((x + 0.5) * sw / W))];
    }
  }
  return out;
}

/** Mean filter with a (2r+1)² window, edges handled by shrinking the window. */
export function boxBlur(src, W, H, r) {
  r = Math.round(r);
  if (r < 1) return Float32Array.from(src);
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  const P = new Float64Array(Math.max(W, H) + 1);
  for (let y = 0; y < H; y++) {
    const o = y * W;
    P[0] = 0;
    for (let x = 0; x < W; x++) P[x + 1] = P[x] + src[o + x];
    for (let x = 0; x < W; x++) {
      const a = x - r < 0 ? 0 : x - r, b = x + r + 1 > W ? W : x + r + 1;
      tmp[o + x] = (P[b] - P[a]) / (b - a);
    }
  }
  for (let x = 0; x < W; x++) {
    P[0] = 0;
    for (let y = 0; y < H; y++) P[y + 1] = P[y] + tmp[y * W + x];
    for (let y = 0; y < H; y++) {
      const a = y - r < 0 ? 0 : y - r, b = y + r + 1 > H ? H : y + r + 1;
      out[y * W + x] = (P[b] - P[a]) / (b - a);
    }
  }
  return out;
}

/**
 * Guided filter (He et al.): smooths `p` while making its edges follow the edges of the
 * guide image `I`. Used to snap the soft AI depth map to the photo's real outlines.
 */
export function guidedFilter(p, I, W, H, r, eps) {
  const N = W * H;
  const II = new Float32Array(N), Ip = new Float32Array(N);
  for (let i = 0; i < N; i++) { II[i] = I[i] * I[i]; Ip[i] = I[i] * p[i]; }
  const mI = boxBlur(I, W, H, r), mp = boxBlur(p, W, H, r);
  const mII = boxBlur(II, W, H, r), mIp = boxBlur(Ip, W, H, r);
  const a = II, b = Ip; // reuse buffers
  for (let i = 0; i < N; i++) {
    const varI = mII[i] - mI[i] * mI[i];
    const cov = mIp[i] - mI[i] * mp[i];
    a[i] = cov / (varI + eps);
    b[i] = mp[i] - a[i] * mI[i];
  }
  const ma = boxBlur(a, W, H, r), mb = boxBlur(b, W, H, r);
  const q = new Float32Array(N);
  for (let i = 0; i < N; i++) q[i] = ma[i] * I[i] + mb[i];
  return q;
}

/**
 * Optimal 1-D k-means on a histogram (exact, by dynamic programming — no local minima)
 * → n-1 cut points in 0..1, ascending. Cuts are placed in the middle of the gap between
 * neighbouring clusters.
 */
export function kmeansCuts(hist, n) {
  const B = hist.length;
  let distinct = 0;
  for (let b = 0; b < B; b++) if (hist[b]) distinct++;
  if (distinct < n) return Array.from({ length: n - 1 }, (_, k) => (k + 1) / n);

  // prefix sums of weight, weight·v, weight·v²
  const W0 = new Float64Array(B + 1), W1 = new Float64Array(B + 1), W2 = new Float64Array(B + 1);
  for (let b = 0; b < B; b++) {
    const h = hist[b], v = b + 0.5;
    W0[b + 1] = W0[b] + h; W1[b + 1] = W1[b] + h * v; W2[b + 1] = W2[b] + h * v * v;
  }
  const cost = (i, j) => { // SSE of bins i..j inclusive
    const w = W0[j + 1] - W0[i];
    if (!w) return 0;
    const s = W1[j + 1] - W1[i];
    return W2[j + 1] - W2[i] - (s * s) / w;
  };
  // dp[k][j]: best cost of splitting bins 0..j into k+1 clusters; arg[k][j]: start of the last one
  const dp = Array.from({ length: n }, () => new Float64Array(B).fill(Infinity));
  const arg = Array.from({ length: n }, () => new Int32Array(B));
  for (let j = 0; j < B; j++) dp[0][j] = cost(0, j);
  for (let k = 1; k < n; k++) {
    for (let j = k; j < B; j++) {
      let best = Infinity, bi = k;
      for (let i = k; i <= j; i++) {
        const c = dp[k - 1][i - 1] + cost(i, j);
        if (c < best) { best = c; bi = i; }
      }
      dp[k][j] = best; arg[k][j] = bi;
    }
  }
  const starts = new Array(n);
  let j = B - 1;
  for (let k = n - 1; k >= 1; k--) { starts[k] = arg[k][j]; j = starts[k] - 1; }

  const cuts = [];
  for (let k = 1; k < n; k++) {
    let last = starts[k] - 1, first = starts[k];
    while (last > 0 && !hist[last]) last--;
    while (first < B - 1 && !hist[first]) first++;
    cuts.push((last + 1 + first) / 2 / B);
  }
  return fixCuts(cuts);
}

/** Keep cut points strictly increasing and inside (0,1). */
/**
 * Suggest how many layers a picture really has. Starts from `maxK` fine depth slices and
 * keeps merging the two neighbouring slices that look most alike until every remaining
 * pair is clearly different, either by a depth gap or by holding different colours.
 * A dark background whose depth drifts slightly comes back as one layer, not three.
 * @param {Float32Array} depth 0..1 per pixel
 * @param {Uint8ClampedArray} rgba picture, same size
 * @returns {{n: number, cuts: number[]}}
 */
export function suggestLayers(depth, rgba, { maxK = 8, minN = 2, maxN = 10, threshold = 0.72, mode = 'fine' } = {}) {
  const N = depth.length, B = 256;
  const hist = new Uint32Array(B);
  for (let p = 0; p < N; p++) hist[Math.min(B - 1, (depth[p] * B) | 0)]++;
  const fine = kmeansCuts(hist, maxK);
  // per-slice statistics: depth sums and a coarse 8×8×8 colour histogram
  const slices = Array.from({ length: maxK }, () => ({ n: 0, s: 0, s2: 0, col: new Float64Array(512) }));
  for (let p = 0; p < N; p++) {
    const d = depth[p];
    let L = 0;
    while (L < fine.length && d >= fine[L]) L++;
    const sl = slices[L], i = p * 4;
    sl.n++; sl.s += d; sl.s2 += d * d;
    sl.col[((rgba[i] >> 5) << 6) | ((rgba[i + 1] >> 5) << 3) | (rgba[i + 2] >> 5)]++;
  }
  let groups = slices.map((s, k) => ({ ...s, hi: k < fine.length ? fine[k] : 1 })).filter((s) => s.n);
  const stats = (g) => { const m = g.s / g.n; return { m, sd: Math.sqrt(Math.max(0, g.s2 / g.n - m * m)) }; };
  // how alike two neighbouring slices are: 1 = same stuff, 0 = clearly different
  const alike = (a, b) => {
    let overlap = 0; // Bhattacharyya coefficient of the colour histograms
    for (let c = 0; c < 512; c++) if (a.col[c] && b.col[c]) overlap += Math.sqrt((a.col[c] / a.n) * (b.col[c] / b.n));
    const A = stats(a), Bs = stats(b);
    const sep = Math.abs(Bs.m - A.m) / (A.sd + Bs.sd + 1e-3); // ~1.7 for an even ramp cut in two
    const gap = Math.min(1, Math.max(0, (sep - 1.5) / 2)); // 0 at a smooth ramp, 1 at a clear gap
    const tiny = Math.min(a.n, b.n) < N * 0.01 ? 0.3 : 0; // a sliver is rarely a layer of its own
    return overlap * (1 - gap) + tiny;
  };
  const merge = (a, b) => {
    const col = new Float64Array(512);
    for (let c = 0; c < 512; c++) col[c] = a.col[c] + b.col[c];
    return { n: a.n + b.n, s: a.s + b.s, s2: a.s2 + b.s2, col, hi: b.hi };
  };
  const fineAlike = groups.slice(0, -1).map((g, k) => alike(g, groups[k + 1]));
  if (mode === 'fine') {
    // judge every boundary between the original thin slices on its own: no cascade
    const keep = groups.slice(0, -1).map((g, k) => fineAlike[k] < threshold ? g.hi : null).filter((v) => v !== null);
    while (keep.length + 1 > maxN) keep.splice(fineAlike.indexOf(Math.max(...fineAlike)), 1);
    const n = Math.max(minN, keep.length + 1);
    return { n, cuts: keep.length + 1 >= minN ? fixCuts(keep) : kmeansCuts(hist, n), fineAlike };
  }
  for (;;) {
    let best = -1, bv = -1;
    for (let k = 0; k + 1 < groups.length; k++) { const v = alike(groups[k], groups[k + 1]); if (v > bv) { bv = v; best = k; } }
    const tooMany = groups.length > maxN;
    if (best < 0 || groups.length <= minN || (bv < threshold && !tooMany)) break;
    groups.splice(best, 2, merge(groups[best], groups[best + 1]));
  }
  const n = Math.max(minN, groups.length);
  const cuts = groups.length >= minN ? groups.slice(0, -1).map((g) => g.hi) : kmeansCuts(hist, n);
  return { n, cuts: fixCuts(cuts), fineAlike };
}

export function fixCuts(cuts, gap = 0.004) {
  const out = cuts.slice();
  for (let i = 0; i < out.length; i++) {
    const lo = (i === 0 ? 0 : out[i - 1]) + gap;
    const hi = 1 - gap * (out.length - i);
    out[i] = Math.min(hi, Math.max(lo, out[i]));
  }
  return out;
}

/**
 * Merge connected regions (4-connected, same label) smaller than `minArea` into the
 * label they share the longest border with. Modifies `labels` in place.
 */
export function cleanupSpecks(labels, W, H, minArea) {
  if (minArea <= 1) return;
  const N = W * H;
  const seen = new Uint8Array(N);
  const queue = new Int32Array(N);
  const counts = new Int32Array(256);
  for (let s = 0; s < N; s++) {
    if (seen[s]) continue;
    const L = labels[s];
    let head = 0, tail = 0;
    queue[tail++] = s; seen[s] = 1;
    while (head < tail) {
      const p = queue[head++], x = p % W;
      if (x > 0 && !seen[p - 1] && labels[p - 1] === L) { seen[p - 1] = 1; queue[tail++] = p - 1; }
      if (x < W - 1 && !seen[p + 1] && labels[p + 1] === L) { seen[p + 1] = 1; queue[tail++] = p + 1; }
      if (p >= W && !seen[p - W] && labels[p - W] === L) { seen[p - W] = 1; queue[tail++] = p - W; }
      if (p < N - W && !seen[p + W] && labels[p + W] === L) { seen[p + W] = 1; queue[tail++] = p + W; }
    }
    if (tail >= minArea) continue;
    counts.fill(0);
    for (let i = 0; i < tail; i++) {
      const p = queue[i], x = p % W;
      if (x > 0 && labels[p - 1] !== L) counts[labels[p - 1]]++;
      if (x < W - 1 && labels[p + 1] !== L) counts[labels[p + 1]]++;
      if (p >= W && labels[p - W] !== L) counts[labels[p - W]]++;
      if (p < N - W && labels[p + W] !== L) counts[labels[p + W]]++;
    }
    let best = -1, bc = 0;
    for (let l = 0; l < 256; l++) if (counts[l] > bc) { bc = counts[l]; best = l; }
    if (best >= 0) for (let i = 0; i < tail; i++) labels[queue[i]] = best;
  }
}

/**
 * Smooth layer outlines into clean, rounded cut-paper shapes. Layers are nested
 * (everything at or in front of layer k), so each "≥ k" mask is blurred and re-thresholded,
 * and the label becomes the number of masks a pixel is still inside. Modifies `labels`.
 */
export function smoothOutlines(labels, W, H, n, r) {
  r = Math.round(r);
  if (r < 1 || n < 2) return;
  const N = W * H;
  const count = new Uint8Array(N);
  const m = new Float32Array(N);
  for (let k = 1; k < n; k++) {
    let any = false;
    for (let p = 0; p < N; p++) { m[p] = labels[p] >= k ? 1 : 0; if (m[p]) any = true; }
    if (!any) continue;
    // two box passes ≈ a soft round kernel, so corners round off instead of going square
    const b = boxBlur(boxBlur(m, W, H, Math.ceil(r / 2)), W, H, Math.ceil(r / 2));
    for (let p = 0; p < N; p++) if (b[p] >= 0.5) count[p]++;
  }
  labels.set(count);
}

/**
 * Second pass over the cut layers: find large connected objects that float in front of the
 * scene (everything at or in front of layer k, not touching the bottom edge where the
 * ground is) and that the first cut split across several layers. Each such object is moved
 * onto a single layer — its median — so it can be cut out in one piece. Ground-connected
 * regions (sea, land) keep their receding strips. Modifies `labels` in place.
 */
export function keepObjectsWhole(labels, W, H, n, minArea) {
  const N = W * H;
  const seen = new Uint8Array(N);
  const queue = new Int32Array(N);
  const hist = new Int32Array(n);
  for (let k = 1; k < n; k++) {
    seen.fill(0);
    for (let s = 0; s < N; s++) {
      if (seen[s] || labels[s] < k) continue;
      let head = 0, tail = 0, bottom = false;
      queue[tail++] = s; seen[s] = 1;
      hist.fill(0);
      while (head < tail) {
        const p = queue[head++], x = p % W;
        hist[labels[p]]++;
        if (p >= N - W) bottom = true;
        if (x > 0 && !seen[p - 1] && labels[p - 1] >= k) { seen[p - 1] = 1; queue[tail++] = p - 1; }
        if (x < W - 1 && !seen[p + 1] && labels[p + 1] >= k) { seen[p + 1] = 1; queue[tail++] = p + 1; }
        if (p >= W && !seen[p - W] && labels[p - W] >= k) { seen[p - W] = 1; queue[tail++] = p - W; }
        if (p < N - W && !seen[p + W] && labels[p + W] >= k) { seen[p + W] = 1; queue[tail++] = p + W; }
      }
      if (bottom || tail < minArea) continue;
      let used = 0;
      for (let l = 0; l < n; l++) if (hist[l]) used++;
      if (used < 2) continue;
      let acc = 0, med = k;
      for (let l = 0; l < n; l++) { acc += hist[l]; if (acc * 2 >= tail) { med = l; break; } }
      for (let i = 0; i < tail; i++) labels[queue[i]] = med;
    }
  }
}

/**
 * Colour check for thin slivers left along the cuts (e.g. a halo of sky around an object).
 * A pixel counts as a sliver when no "core" of its own layer (pixels further than `band`
 * from any boundary) is within reach — it's part of something thinner than about 2×band.
 * Each sliver pixel moves to the nearby layer whose core average colour it matches best.
 * Thick regions (sea strips, an object's body) are never touched, so real cuts stay put.
 * Repeated `iters` times. Modifies `labels` in place.
 */
export function snapToColours(labels, rgba, W, H, n, band, iters = 3) {
  band = Math.round(band);
  if (band < 1 || n < 2) return;
  const N = W * H;
  const col = [0, 1, 2].map((c) => {
    const a = new Float32Array(N);
    for (let p = 0; p < N; p++) a[p] = rgba[p * 4 + c];
    return boxBlur(a, W, H, 1); // ignore single-pixel grain
  });
  const R = band * 2;
  const edge = new Uint8Array(N);
  const core = new Float32Array(N), cr = new Float32Array(N), cg = new Float32Array(N), cb = new Float32Array(N);
  const bestD = new Float32Array(N), bestL = new Uint8Array(N), ownCore = new Float32Array(N);
  for (let it = 0; it < iters; it++) {
    for (let p = 0; p < N; p++) {
      const x = p % W, L = labels[p];
      edge[p] = (x > 0 && labels[p - 1] !== L) || (x < W - 1 && labels[p + 1] !== L) ||
        (p >= W && labels[p - W] !== L) || (p < N - W && labels[p + W] !== L) ? 1 : 0;
    }
    const dist = distanceFrom(edge, W, H);
    bestD.fill(Infinity);
    ownCore.fill(0);
    for (let l = 0; l < n; l++) {
      let any = false;
      for (let p = 0; p < N; p++) {
        const c = labels[p] === l && dist[p] > band ? 1 : 0;
        core[p] = c; cr[p] = col[0][p] * c; cg[p] = col[1][p] * c; cb[p] = col[2][p] * c;
        if (c) any = true;
      }
      if (!any) continue;
      const mc = boxBlur(core, W, H, R), mr = boxBlur(cr, W, H, R), mg = boxBlur(cg, W, H, R), mb = boxBlur(cb, W, H, R);
      for (let p = 0; p < N; p++) {
        if (dist[p] > band) continue;           // only pixels near a cut
        if (labels[p] === l) ownCore[p] = mc[p];
        if (mc[p] < 0.02) continue;             // only layers that are really present nearby
        const k = 1 / mc[p];
        const dr = col[0][p] - mr[p] * k, dg = col[1][p] - mg[p] * k, db = col[2][p] - mb[p] * k;
        const d = dr * dr + dg * dg + db * db;
        if (d < bestD[p]) { bestD[p] = d; bestL[p] = l; }
      }
    }
    let moved = 0;
    for (let p = 0; p < N; p++) {
      if (dist[p] <= band && ownCore[p] < 0.02 && bestD[p] < Infinity && bestL[p] !== labels[p]) { labels[p] = bestL[p]; moved++; }
    }
    if (!moved) break;
  }
}

/**
 * Despeckle by Gaussian vote: each layer's mask is Gaussian-blurred (three box passes ≈ a
 * Gaussian of the given sigma) and every pixel goes to the layer with the strongest blurred
 * value. Specks, blotches and ragged fringes narrower than about sigma are outvoted by the
 * layer around them; solid regions are unchanged. Modifies `labels` in place.
 */
export function despeckle(labels, W, H, n, sigma) {
  if (sigma < 0.5 || n < 2) return;
  const N = W * H;
  const r = Math.max(1, Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2));
  const best = new Float32Array(N).fill(-1), out = new Uint8Array(N);
  const m = new Float32Array(N);
  for (let l = 0; l < n; l++) {
    let any = false;
    for (let p = 0; p < N; p++) { m[p] = labels[p] === l ? 1 : 0; if (m[p]) any = true; }
    if (!any) continue;
    const b = boxBlur(boxBlur(boxBlur(m, W, H, r), W, H, r), W, H, r);
    for (let p = 0; p < N; p++) {
      const v = b[p] + (labels[p] === l ? 1e-4 : 0); // ties keep the current layer
      if (v > best[p]) { best[p] = v; out[p] = l; }
    }
  }
  labels.set(out);
}

/**
 * One-click object pick ("magic wand"): grows from `seed` through 4-connected pixels whose
 * colour stays within `tol` of the region's running average colour, then fills enclosed
 * holes (anything not reachable from the image border without crossing the region) smaller
 * than `holeMax` px. `col` is three Float32Array colour channels.
 * @returns {Uint8Array} mask
 */
export function pickObject(col, W, H, seed, tol, holeMax) {
  const N = W * H, mask = new Uint8Array(N), queue = new Int32Array(N);
  const t2 = tol * tol;
  let r = col[0][seed], g = col[1][seed], b = col[2][seed], cnt = 1;
  let head = 0, tail = 0;
  queue[tail++] = seed; mask[seed] = 1;
  while (head < tail) {
    const p = queue[head++], x = p % W;
    const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
    for (const q of nb) {
      if (q < 0 || mask[q]) continue;
      const k = 1 / cnt;
      const dr = col[0][q] - r * k, dg = col[1][q] - g * k, db = col[2][q] - b * k;
      if (dr * dr + dg * dg + db * db > t2) continue;
      mask[q] = 1; queue[tail++] = q;
      r += col[0][q]; g += col[1][q]; b += col[2][q]; cnt++;
    }
  }
  fillHoles(mask, W, H, holeMax);
  return mask;
}

/**
 * Fill enclosed pockets of up to `holeMax` pixels inside `mask` (in place): flood the
 * outside from the picture border; whatever unmasked area is left over is a hole.
 */
export function fillHoles(mask, W, H, holeMax) {
  const N = W * H, queue = new Int32Array(N), outside = new Uint8Array(N);
  let head = 0, tail = 0;
  for (let p = 0; p < N; p++) {
    const x = p % W, y = (p / W) | 0;
    if ((x === 0 || y === 0 || x === W - 1 || y === H - 1) && !mask[p]) { outside[p] = 1; queue[tail++] = p; }
  }
  while (head < tail) {
    const p = queue[head++], x = p % W;
    const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
    for (const q of nb) if (q >= 0 && !mask[q] && !outside[q]) { outside[q] = 1; queue[tail++] = q; }
  }
  const seen = outside; // reuse: pockets are marked as they're visited
  for (let s = 0; s < N; s++) {
    if (mask[s] || seen[s]) continue;
    head = tail = 0; queue[tail++] = s; seen[s] = 1;
    while (head < tail) {
      const p = queue[head++], x = p % W;
      const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
      for (const q of nb) if (q >= 0 && !mask[q] && !seen[q]) { seen[q] = 1; queue[tail++] = q; }
    }
    if (tail <= holeMax) for (let i = 0; i < tail; i++) mask[queue[i]] = 1;
  }
  return mask;
}

/**
 * For drag-picking: returns grow(seed, tol, into), which grows the object under `seed` by
 * colour (same rule as pickObject) and marks it in `into`. Cost is proportional to the
 * object's size, so it can run on every pointer move; call fillHoles once at the end.
 * A region that grows past `maxArea` is background the stroke crossed on its way between
 * objects: it is undone, remembered, and never grown again (returns -1).
 * @returns {(seed: number, tol: number, into: Uint8Array) => number} pixels newly marked
 */
export function makeGrower(col, W, H, maxArea = Infinity) {
  const N = W * H, stamp = new Uint32Array(N), queue = new Int32Array(N), skip = new Uint8Array(N);
  const fresh = new Int32Array(N);
  let gen = 0;
  return (seed, tol, into) => {
    if (skip[seed]) return -1;
    gen++;
    const t2 = tol * tol;
    let r = col[0][seed], g = col[1][seed], b = col[2][seed], cnt = 1, head = 0, tail = 0, added = 0;
    queue[tail++] = seed; stamp[seed] = gen;
    if (!into[seed]) { into[seed] = 1; fresh[added++] = seed; }
    while (head < tail) {
      if (tail > maxArea) {
        for (let i = 0; i < added; i++) into[fresh[i]] = 0;
        for (let i = 0; i < tail; i++) skip[queue[i]] = 1;
        return -1;
      }
      const p = queue[head++], x = p % W;
      const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
      for (const q of nb) {
        if (q < 0 || stamp[q] === gen) continue;
        const k = 1 / cnt;
        const dr = col[0][q] - r * k, dg = col[1][q] - g * k, db = col[2][q] - b * k;
        if (dr * dr + dg * dg + db * db > t2) continue;
        stamp[q] = gen; queue[tail++] = q;
        if (!into[q]) { into[q] = 1; fresh[added++] = q; }
        r += col[0][q]; g += col[1][q]; b += col[2][q]; cnt++;
      }
    }
    return added;
  };
}

/**
 * Pick the clicked object and every other object of the same colour anywhere in the
 * picture (all the clouds, all the stars…). Each match is grown with pickObject so it
 * gets a clean outline and its holes filled, exactly as if it had been clicked.
 */
export function pickSimilar(col, W, H, seed, tol, holeMax) {
  const N = W * H, mask = pickObject(col, W, H, seed, tol, holeMax);
  // which picture edges a mask touches (bit 1 left, 2 right, 4 top, 8 bottom)
  const edges = (m) => {
    let e = 0;
    for (let y = 0; y < H; y++) { if (m[y * W]) e |= 1; if (m[y * W + W - 1]) e |= 2; }
    for (let x = 0; x < W; x++) { if (m[x]) e |= 4; if (m[N - W + x]) e |= 8; }
    return e;
  };
  const kind = edges(mask);
  let r = 0, g = 0, b = 0, A = 0;
  for (let p = 0; p < N; p++) if (mask[p]) { r += col[0][p]; g += col[1][p]; b += col[2][p]; A++; }
  r /= A; g /= A; b /= A;
  const near = (p) => { const dr = col[0][p] - r, dg = col[1][p] - g, db = col[2][p] - b; return dr * dr + dg * dg + db * db; };
  const t2 = (tol * 0.6) ** 2; // stricter than the grow, so only real look-alikes start a match
  const minArea = Math.max(25, Math.round(A * 0.03));
  const seen = new Uint8Array(N), queue = new Int32Array(N);
  let found = 1;
  for (let s = 0; s < N && found < 200; s++) {
    if (mask[s] || seen[s] || near(s) > t2) continue;
    // connected patch of look-alike pixels; keep it if it's object-sized
    let head = 0, tail = 0, best = s, bd = Infinity;
    queue[tail++] = s; seen[s] = 1;
    while (head < tail) {
      const p = queue[head++], x = p % W, d = near(p);
      if (d < bd) { bd = d; best = p; }
      const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
      for (const q of nb) if (q >= 0 && !seen[q] && !mask[q] && near(q) <= t2) { seen[q] = 1; queue[tail++] = q; }
    }
    if (tail < minArea) continue;
    const m = pickObject(col, W, H, best, tol, holeMax);
    let area = 0;
    for (let p = 0; p < N; p++) if (m[p]) { area++; seen[p] = 1; }
    // a look-alike must be the same kind of thing: not far bigger than the one clicked
    // (that's background it leaked into), and floating if the clicked one floats, or
    // reaching the same picture edges if the clicked one is a band running off the edge
    const e = edges(m);
    if (area > A * 4 + 100 || (kind === 0 ? e !== 0 : (e & kind) === 0)) continue;
    for (let p = 0; p < N; p++) if (m[p]) mask[p] = 1;
    found++;
  }
  return { mask, found };
}

/**
 * Give a smooth fill real texture: copies fine detail (paper grain, specks, stars — the
 * image minus its local average) from visible parts of the layer onto every filled pixel,
 * in `block`-sized patches, each taken from a random place that is almost all visible.
 * `fill` (RGBA bytes) is modified in place for pixels where `known` is 0.
 */
export function addTexture(fill, rgba, known, W, H, block = 24, seed = 1, CAP = 2.5) {
  const N = W * H;
  // detail is only trusted well inside the visible area
  const fromHidden = distanceFrom(Uint8Array.from(known, (k) => 1 - k), W, H);
  const valid = new Uint8Array(N);
  let nValid = 0;
  for (let p = 0; p < N; p++) if (fromHidden[p] > 4) { valid[p] = 1; nValid++; }
  if (nValid < block * block * 4) return;
  const strong = new Uint8Array(N);
  const detail = [0, 1, 2].map((c) => {
    const a = new Float32Array(N);
    for (let p = 0; p < N; p++) a[p] = rgba[p * 4 + c];
    const lo = boxBlur(a, W, H, 3);
    let s2 = 0;
    for (let p = 0; p < N; p++) { a[p] -= lo[p]; if (valid[p]) s2 += a[p] * a[p]; }
    // cap at the typical grain level so occasional strong features (a moon edge, a bright
    // star) aren't stamped around the fill — only the everyday texture is copied
    const cap = CAP * Math.sqrt(s2 / nValid);
    for (let p = 0; p < N; p++) {
      if (Math.abs(a[p]) > cap) strong[p] = 1;
      a[p] = a[p] > cap ? cap : a[p] < -cap ? -cap : a[p];
    }
    return a;
  });
  // don't copy from around strong features (stars, the moon's edge): their halo would turn
  // into stray dots in the fill
  const nearStrong = distanceFrom(strong, W, H);
  for (let p = 0; p < N; p++) if (nearStrong[p] <= 4) valid[p] = 0;
  let s = seed >>> 0 || 1;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let by = 0; by < H; by += block) {
    for (let bx = 0; bx < W; bx += block) {
      // skip blocks with nothing to fill
      let need = false;
      for (let y = by; y < Math.min(H, by + block) && !need; y += 3) for (let x = bx; x < Math.min(W, bx + block); x += 3) if (!known[y * W + x]) { need = true; break; }
      if (!need) continue;
      let sx = -1, sy = -1;
      for (let t = 0; t < 40; t++) {
        const cx = Math.floor(rnd() * Math.max(1, W - block)), cy = Math.floor(rnd() * Math.max(1, H - block));
        let ok = 0, all = 0;
        for (let y = 0; y < block; y += 4) for (let x = 0; x < block; x += 4) { all++; if (valid[(cy + y) * W + cx + x]) ok++; }
        if (ok >= all * 0.95) { sx = cx; sy = cy; break; }
      }
      if (sx < 0) continue;
      for (let y = 0; y < block && by + y < H; y++) {
        for (let x = 0; x < block && bx + x < W; x++) {
          const p = (by + y) * W + bx + x;
          if (known[p]) continue;
          const q = (sy + y) * W + sx + x;
          if (!valid[q]) continue;
          for (let c = 0; c < 3; c++) {
            const v = fill[p * 4 + c] + detail[c][q];
            fill[p * 4 + c] = v < 0 ? 0 : v > 255 ? 255 : v;
          }
        }
      }
    }
  }
}

/**
 * Automatic Pick-object loop. Splits the picture into colour regions by growing from seed
 * points (the same running-average flood as the one-click picker), then treats every region
 * between `minArea` and `maxArea` pixels as an object: its enclosed holes are filled and the
 * whole thing moves onto the layer most of it is already on. With `lift`, objects sitting on
 * the back layer (clouds, a moon) are moved one layer forward so they get their own sheet.
 * Modifies `labels` in place. Returns the number of objects handled.
 */
export function autoPickObjects(col, labels, W, H, n, { tol = 60, minArea = 400, maxArea = Infinity, step = 6, lift = true } = {}) {
  const N = W * H, t2 = tol * tol;
  const region = new Int32Array(N).fill(-1), queue = new Int32Array(N);
  const objects = [];
  let rid = 0;
  for (let sy = step >> 1; sy < H; sy += step) {
    for (let sx = step >> 1; sx < W; sx += step) {
      const s = sy * W + sx;
      if (region[s] >= 0) continue;
      let r = col[0][s], g = col[1][s], b = col[2][s], cnt = 1, head = 0, tail = 0;
      queue[tail++] = s; region[s] = rid;
      let x0 = sx, x1 = sx, y0 = sy, y1 = sy;
      while (head < tail) {
        const p = queue[head++], x = p % W, y = (p / W) | 0;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
        for (const q of nb) {
          if (q < 0 || region[q] >= 0) continue;
          const k = 1 / cnt;
          const dr = col[0][q] - r * k, dg = col[1][q] - g * k, db = col[2][q] - b * k;
          if (dr * dr + dg * dg + db * db > t2) continue;
          region[q] = rid; queue[tail++] = q;
          r += col[0][q]; g += col[1][q]; b += col[2][q]; cnt++;
        }
      }
      if (tail >= minArea && tail <= maxArea) objects.push({ id: rid, x0, x1, y0, y1, pixels: queue.slice(0, tail) });
      rid++;
    }
  }
  const hist = new Int32Array(n);
  for (const o of objects) {
    // fill enclosed holes (crease lines, small details) inside the object's bounding box
    const bw = o.x1 - o.x0 + 1, bh = o.y1 - o.y0 + 1, bn = bw * bh;
    const inObj = new Uint8Array(bn), outside = new Uint8Array(bn), q2 = new Int32Array(bn);
    for (const p of o.pixels) inObj[((p / W | 0) - o.y0) * bw + (p % W) - o.x0] = 1;
    let h = 0, t = 0;
    for (let i = 0; i < bn; i++) {
      const x = i % bw, y = (i / bw) | 0;
      if (!inObj[i] && (x === 0 || y === 0 || x === bw - 1 || y === bh - 1)) { outside[i] = 1; q2[t++] = i; }
    }
    while (h < t) {
      const i = q2[h++], x = i % bw;
      const nb = [x > 0 ? i - 1 : -1, x < bw - 1 ? i + 1 : -1, i >= bw ? i - bw : -1, i < bn - bw ? i + bw : -1];
      for (const j of nb) if (j >= 0 && !inObj[j] && !outside[j]) { outside[j] = 1; q2[t++] = j; }
    }
    const all = [];
    for (let i = 0; i < bn; i++) if (!outside[i]) all.push((o.y0 + ((i / bw) | 0)) * W + o.x0 + (i % bw));
    hist.fill(0);
    for (const p of all) hist[labels[p]]++;
    let L = 0;
    for (let l = 1; l < n; l++) if (hist[l] > hist[L]) L = l;
    if (lift && L === 0 && n > 1) L = 1;
    for (const p of all) labels[p] = L;
  }
  return objects.length;
}

/** Approximate Euclidean distance (8-neighbour chamfer) from every pixel to the nearest mask pixel. */
export function distanceFrom(mask, W, H) {
  const N = W * H, INF = 1e9, D = Math.SQRT2;
  const d = new Float32Array(N);
  for (let i = 0; i < N; i++) d[i] = mask[i] ? 0 : INF;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x; let v = d[p];
      if (v === 0) continue;
      if (x > 0) v = Math.min(v, d[p - 1] + 1);
      if (y > 0) {
        v = Math.min(v, d[p - W] + 1);
        if (x > 0) v = Math.min(v, d[p - W - 1] + D);
        if (x < W - 1) v = Math.min(v, d[p - W + 1] + D);
      }
      d[p] = v;
    }
  }
  for (let y = H - 1; y >= 0; y--) {
    for (let x = W - 1; x >= 0; x--) {
      const p = y * W + x; let v = d[p];
      if (v === 0) continue;
      if (x < W - 1) v = Math.min(v, d[p + 1] + 1);
      if (y < H - 1) {
        v = Math.min(v, d[p + W] + 1);
        if (x < W - 1) v = Math.min(v, d[p + W + 1] + D);
        if (x > 0) v = Math.min(v, d[p + W - 1] + D);
      }
      d[p] = v;
    }
  }
  return d;
}

/**
 * Push-pull hole filling: every pixel where `known` is 0 gets a smooth colour diffused in
 * from the nearby known pixels. Returns RGBA bytes (alpha 255).
 */
export function pushPullFill(rgba, known, W, H) {
  const levels = [];
  let w = W, h = H;
  let col = new Float32Array(w * h * 3), wt = new Float32Array(w * h);
  for (let p = 0; p < w * h; p++) {
    if (!known[p]) continue;
    col[p * 3] = rgba[p * 4]; col[p * 3 + 1] = rgba[p * 4 + 1]; col[p * 3 + 2] = rgba[p * 4 + 2];
    wt[p] = 1;
  }
  levels.push({ w, h, col, wt });

  // push: build a pyramid of weighted averages
  while (w > 1 || h > 1) {
    const nw = Math.ceil(w / 2), nh = Math.ceil(h / 2);
    const nc = new Float32Array(nw * nh * 3), nwt = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        let r = 0, g = 0, b = 0, ws = 0;
        for (let dy = 0; dy < 2; dy++) {
          const sy = 2 * y + dy; if (sy >= h) continue;
          for (let dx = 0; dx < 2; dx++) {
            const sx = 2 * x + dx; if (sx >= w) continue;
            const q = sy * w + sx, a = wt[q];
            if (a > 0) { r += col[q * 3] * a; g += col[q * 3 + 1] * a; b += col[q * 3 + 2] * a; ws += a; }
          }
        }
        if (ws > 0) {
          const o = y * nw + x;
          nc[o * 3] = r / ws; nc[o * 3 + 1] = g / ws; nc[o * 3 + 2] = b / ws;
          nwt[o] = ws > 1 ? 1 : ws;
        }
      }
    }
    w = nw; h = nh; col = nc; wt = nwt;
    levels.push({ w, h, col, wt });
  }
  const top = levels[levels.length - 1];
  if (top.wt[0] === 0) { top.col.fill(128); }
  top.wt[0] = 1;

  // pull: fill gaps from the coarser level, bilinearly upsampled
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l], P = levels[l + 1];
    for (let y = 0; y < L.h; y++) {
      let fy = (y + 0.5) / 2 - 0.5;
      fy = fy < 0 ? 0 : fy > P.h - 1 ? P.h - 1 : fy;
      const y0 = fy | 0, y1 = Math.min(y0 + 1, P.h - 1), ty = fy - y0;
      for (let x = 0; x < L.w; x++) {
        const p = y * L.w + x, a = L.wt[p];
        if (a >= 1) continue;
        let fx = (x + 0.5) / 2 - 0.5;
        fx = fx < 0 ? 0 : fx > P.w - 1 ? P.w - 1 : fx;
        const x0 = fx | 0, x1 = Math.min(x0 + 1, P.w - 1), tx = fx - x0;
        const i00 = (y0 * P.w + x0) * 3, i01 = (y0 * P.w + x1) * 3;
        const i10 = (y1 * P.w + x0) * 3, i11 = (y1 * P.w + x1) * 3;
        for (let c = 0; c < 3; c++) {
          const top_ = P.col[i00 + c] + (P.col[i01 + c] - P.col[i00 + c]) * tx;
          const bot = P.col[i10 + c] + (P.col[i11 + c] - P.col[i10 + c]) * tx;
          const v = top_ + (bot - top_) * ty;
          L.col[p * 3 + c] = L.col[p * 3 + c] * a + v * (1 - a);
        }
        L.wt[p] = 1;
      }
    }
  }

  const out = new Uint8ClampedArray(W * H * 4);
  const c0 = levels[0].col;
  for (let p = 0; p < W * H; p++) {
    out[p * 4] = c0[p * 3]; out[p * 4 + 1] = c0[p * 3 + 1]; out[p * 4 + 2] = c0[p * 3 + 2]; out[p * 4 + 3] = 255;
  }
  return out;
}
