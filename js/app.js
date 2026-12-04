import {
  resample, resampleNearest, boxBlur, guidedFilter, kmeansCuts, fixCuts, suggestLayers,
  cleanupSpecks, smoothOutlines, pickSimilar, makeGrower, fillHoles, addTexture, autoPickObjects, keepObjectsWhole, snapToColours, despeckle, pickObject, distanceFrom, pushPullFill,
} from './imageops.js';
import { estimateDepth, preloadDepth } from './depth.js';
import { askModels } from './consent.js';
import { makeZip, readZip, crc32 } from './zip.js';
import { GLView } from './gl.js';
import { Zoom } from './zoom.js';
import { History } from './undo.js';
import { layout, traceOutlines, sheetSvg, makePdf, printThenCutSize, pngWithDpi, PRINT_THEN_CUT } from './print.js';
import { outlinesFor, resetSegment, segmentLoaded } from './segment.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const num = (id) => +$('#' + id).value;
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

// ───────────────────────── state ─────────────────────────
const S = {
  name: 'photo',
  source: null,           // ImageBitmap of the original photo
  W: 0, H: 0,
  rgba: null,             // Uint8ClampedArray, working resolution
  gray: null,             // Float32Array 0..1, guide for edge snapping
  depthSrc: null,         // { data, w, h, label } as produced by the model / loaded map
  depth: null,            // Float32Array 0..1 (1 = near), processed, working resolution
  hist: new Uint32Array(256),
  n: 4,
  cuts: [],
  base: null,             // Uint8Array labels from depth (after speck cleanup)
  labels: null,           // base + brush overrides
  overrides: null,        // Int8Array, -1 = no override
  counts: [],
  history: new History(25),  // undo history for brush/pick edits (keeps only what changed)
  active: 0,
  view: 'layers',
  brushMode: 'paint',
  layerCache: null,       // built export layers (ImageData[])
  gl: null,
};
globalThis.slicer = S; // handy for debugging / automated tests

// ───────────────────────── helpers ─────────────────────────
function hslToRgb(h, s, l) {
  const k = (n) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = (n) => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}
const layerColors = (n) => Array.from({ length: n }, (_, i) =>
  hslToRgb(n === 1 ? 220 : 220 - (i / (n - 1)) * 220, 0.75, 0.56));
const css = ([r, g, b]) => `rgb(${r},${g},${b})`;
const layerTag = (i) => (i === 0 ? 'back' : i === S.n - 1 ? 'front' : '');
const pad = (i) => String(i).padStart(2, '0');
/** The name the person gave a sheet ("clouds", "whale"), or '' */
const sheetName = (i) => (S.names?.[i] ?? '').trim();
const slug = (t) => t.toLowerCase().normalize('NFKD').replace(/[^\w]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40);

function downloadBlob(blob, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function canvasFromImageData(img) {
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}
const toPng = (canvas) => new Promise((r) => canvas.toBlob(r, 'image/png'));

// busy overlay
const busy = {
  show(msg, detail = '', frac = null) {
    $('#busy').classList.remove('hidden');
    $('#busy .msg').textContent = msg;
    $('#busy .detail').textContent = detail;
    const bar = $('#busy .bar');
    bar.classList.toggle('indeterminate', frac == null);
    bar.querySelector('i').style.width = frac == null ? '' : `${Math.round(frac * 100)}%`;
  },
  hide() { $('#busy').classList.add('hidden'); },
};

function setStatus(text, cls = '') {
  const el = $('#depthStatus');
  el.textContent = text;
  el.className = 'status ' + cls;
}

/** Buttons that need a picture: turned on once one is open (photo, example or project). */
function enablePictureButtons() {
  $$('#redoDepthBtn, #loadDepthBtn, #autoBtn, #zipBtn, #depthBtn, #saveBtn, #cutBtn, #pdfBtn, #ptcBtn, #viewerBtn').forEach((b) => (b.disabled = false));
}

// ───────────────────────── loading ─────────────────────────
async function openFile(file) {
  if (file && file.name?.toLowerCase().endsWith(PROJECT_EXT)) return openProject(file);
  if (!file || !file.type.startsWith('image/')) return;
  try {
    busy.show('Opening photo…');
    S.source = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch (e) {
    busy.hide();
    setStatus('Could not open that image: ' + e.message, 'warn');
    return;
  }
  S.name = (file.name || 'photo').replace(/\.[^.]+$/, '') || 'photo';
  S.depthSrc = null;
  S.overrides = null;
  S.touch = null;
  S.names = [];
  S.history.clear();
  S.active = 0;
  setupWorking();
  $('#drop').classList.add('hidden');
  enablePictureButtons();
  setView(S.view === '3d' ? 'layers' : S.view);
  await runDepth();
}

/** (Re)build the working-resolution buffers from the source photo. */
function setupWorking() {
  const src = S.source;
  let limit = num('procSize') || Infinity;
  limit = Math.min(limit, S.gl.maxSize);
  const s = Math.min(1, limit / Math.max(src.width, src.height));
  const W = Math.max(1, Math.round(src.width * s)), H = Math.max(1, Math.round(src.height * s));

  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(src, 0, 0, W, H);
  S.workCanvas = c;
  S.rgba = ctx.getImageData(0, 0, W, H).data;

  const g = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) g[i] = (S.rgba[i * 4] * 0.299 + S.rgba[i * 4 + 1] * 0.587 + S.rgba[i * 4 + 2] * 0.114) / 255;
  S.gray = g;

  // carry brush edits over a resolution change
  if (S.overrides && (S.W !== W || S.H !== H)) S.overrides = resampleNearest(S.overrides, S.W, S.H, W, H, Int8Array);
  if (S.touch && (S.W !== W || S.H !== H)) S.touch = S.touch.map((t) => t && resampleNearest(t, S.W, S.H, W, H, Uint8Array));
  if (!S.overrides) S.overrides = new Int8Array(W * H).fill(-1);
  if (S.W !== W || S.H !== H) S.history.clear();

  if (S.W !== W || S.H !== H) S.zoom?.reset();
  S.W = W; S.H = H;
  S.col = null; // colour channels for the object picker, built on first use
  resetSegment();
  S.imageKey = (S.imageKey ?? 0) + 1;
  aiPick.masks = null;
  S.base = new Uint8Array(W * H);
  S.labels = new Uint8Array(W * H);
  S.gl.setSize(W, H);
  S.gl.setImage(S.rgba);
  S.gl.setOverrides(S.overrides);
  if (S.depthSrc) prepareDepth();
}

/** Turn model download progress events into "x / y MB". */
function downloadMeter(files, e) {
  files.set(e.file, e);
  let loaded = 0, total = 0;
  for (const f of files.values()) { loaded += f.loaded; total += f.total; }
  return { loaded, total, text: `${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB` };
}

async function runDepth(explicit = false) {
  busy.hide(); // don't cover the question, if one is asked
  if (!(await askModels({ force: explicit }))) {
    // no model: start from a blank back layer, so objects are picked by hand (or a depth map is loaded)
    S.depthSrc = { data: new Float32Array([0]), w: 1, h: 1, label: 'none' };
    setStatus('Depth model not downloaded. Everything starts on the back layer: pick each object onto its layer, or load a depth map. Press Re-estimate to download the model.', 'warn');
    prepareDepth();
    autoCuts();
    $('#startFrom').value = 'blank';
    $('#startFrom').dispatchEvent(new Event('change')); // relabels
    busy.hide();
    return;
  }
  setStatus('Estimating depth…');
  busy.show('Loading depth model…', 'First run downloads the model (cached afterwards).', null);
  const files = new Map();
  try {
    const d = await estimateDepth(S.workCanvas, (e) => {
      if (e.status === 'progress' && e.total) {
        files.set(e.file, e);
        let loaded = 0, total = 0;
        for (const f of files.values()) { loaded += f.loaded; total += f.total; }
        busy.show('Downloading depth model…', `${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`, loaded / total);
      } else if (e.status === 'running') {
        busy.show('Estimating depth…', `Running on ${e.label}`, null);
      }
    });
    S.depthSrc = d;
    setStatus(`Depth estimated with Depth Anything V2 on ${d.label}.`, 'ok');
  } catch (err) {
    console.error(err);
    S.depthSrc = { data: new Float32Array([0]), w: 1, h: 1, label: 'none' };
    setStatus('The depth model could not run here (' + (err.message || err) +
      '). You can load a depth map, or paint the layers by hand with the brush.', 'warn');
  }
  await nextFrame();
  busy.show('Slicing…');
  await nextFrame();
  prepareDepth();
  autoCuts();
  relabel();
  busy.hide();
}

async function loadDepthMap(file) {
  if (!file || !S.source) return;
  const bmp = await createImageBitmap(file);
  const c = document.createElement('canvas');
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const px = ctx.getImageData(0, 0, c.width, c.height).data;
  const data = new Float32Array(c.width * c.height);
  for (let i = 0; i < data.length; i++) data[i] = (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255;
  S.depthSrc = { data, w: c.width, h: c.height, label: 'file' };
  setStatus(`Using depth map “${file.name}” (white = near).`, 'ok');
  prepareDepth();
  autoCuts();
  relabel();
}

// ───────────────────────── depth → layers ─────────────────────────
function prepareDepth() {
  const { W, H, depthSrc } = S;
  let d = resample(depthSrc.data, depthSrc.w, depthSrc.h, W, H);
  if ($('#invert').checked) for (let i = 0; i < d.length; i++) d[i] = 1 - d[i];
  const smooth = num('smooth');
  if (smooth > 0) d = boxBlur(boxBlur(d, W, H, smooth), W, H, smooth);
  const snap = num('snap');
  if (snap > 0) d = guidedFilter(d, S.gray, W, H, snap, 1e-3);
  const hist = new Uint32Array(256);
  for (let i = 0; i < d.length; i++) {
    const v = d[i] < 0 ? 0 : d[i] > 1 ? 1 : d[i];
    d[i] = v;
    hist[Math.min(255, (v * 256) | 0)]++;
  }
  S.depth = d;
  S.hist = hist;
  S.gl.setDepth(d);
  S.suggest = suggestLayers(d, S.rgba);
  showSuggestion();
}

/** "This picture looks like N layers" hint under the layer count, with a button to use it. */
function showSuggestion() {
  const sg = S.suggest, el = $('#suggest');
  if (!sg || $('#startFrom').value === 'blank') { el.classList.add('hidden'); return; }
  el.classList.remove('hidden');
  const same = sg.n === S.n;
  $('#suggestText').textContent = same
    ? `This picture looks like ${sg.n} layers.`
    : `This picture looks like ${sg.n} layers (neighbouring slices that share the same colours and have no clear depth gap are counted as one).`;
  $('#suggestBtn').textContent = same ? 'Use suggested cut points' : `Use ${sg.n} layers`;
}

function autoCuts() {
  S.cuts = kmeansCuts(S.hist, S.n);
}

/** Compute labels from depth + cuts, clean specks, apply brush overrides. */
function relabel() {
  const { depth, cuts, W, H, base, labels, overrides } = S;
  if (!depth) return;
  const N = W * H;
  if ($('#startFrom').value === 'blank') {
    // everything stays on the back layer until it's picked onto another one
    base.fill(0);
    S.autoObjects = [];
  } else {
  for (let p = 0; p < N; p++) {
    const d = depth[p];
    let L = 0;
    for (let c = 0; c < cuts.length; c++) if (d >= cuts[c]) L++;
    base[p] = L;
  }
  const sp = num('specks');
  cleanupSpecks(base, W, H, sp * sp);
  snapToColours(base, S.rgba, W, H, S.n, num('colour'));
  cleanupSpecks(base, W, H, sp * sp);
  if ($('#wholeObjects').checked) keepObjectsWhole(base, W, H, S.n, Math.round(N * 0.005));
  if ($('#autoPick').checked) {
    S.autoObjects = autoPickObjects(colourChannels(), base, W, H, S.n, {
      tol: num('autoTol'), minArea: Math.round(N * 0.002), maxArea: Math.round(N * 0.2), lift: $('#lift').checked,
    });
  }
  despeckle(base, W, H, S.n, num('despeckle'));
  smoothOutlines(base, W, H, S.n, num('outline'));
  cleanupSpecks(base, W, H, sp * sp); // smoothing can leave tiny slivers
  }
  applyOverrides();
  S.gl.setLabels(labels);
  updateCounts();
  invalidate();
  render();
  renderHist();
  renderLayerList();
}

function applyOverrides() {
  const { base, labels, overrides } = S;
  for (let p = 0; p < base.length; p++) labels[p] = overrides[p] >= 0 ? overrides[p] : base[p];
}

function updateCounts() {
  const c = new Array(S.n).fill(0);
  for (let p = 0; p < S.labels.length; p++) c[S.labels[p]]++;
  S.counts = c;
}

function invalidate() {
  S.layerCache = null;
  if (S.view === '3d' || S.view === 'sheets') schedule3D();
  scheduleFloatCheck();
}

// ───────────────────────── floating pieces (card builds) ─────────────────────────
// On card or foam board, a piece of a sheet that doesn't connect to the sheet's outer edge
// (a cloud, a bird) falls off once it's cut out. On clear perspex that's fine: the sheet
// holds it. So for the solid "everything in front" sheets, find such pieces and say so.
let floatTimer = 0;
function scheduleFloatCheck() {
  clearTimeout(floatTimer);
  floatTimer = setTimeout(checkFloating, 400);
}

/** Pieces of each sheet (as cut for card: this layer and everything in front) not joined to the picture's edge. */
function findFloating() {
  const { W, H, labels } = S, N = W * H, minArea = Math.max(40, Math.round(N * 0.0005));
  const out = [], seen = new Uint8Array(N), queue = new Int32Array(N);
  for (let i = 1; i < S.n; i++) {
    seen.fill(0);
    let head = 0, tail = 0;
    // everything on this sheet that's reachable from the border stays attached
    for (let p = 0; p < N; p++) {
      const x = p % W, y = (p / W) | 0;
      if ((x === 0 || y === 0 || x === W - 1 || y === H - 1) && labels[p] >= i) { seen[p] = 1; queue[tail++] = p; }
    }
    const flood = () => {
      while (head < tail) {
        const p = queue[head++], x = p % W;
        const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p >= W ? p - W : -1, p < N - W ? p + W : -1];
        for (const q of nb) if (q >= 0 && !seen[q] && labels[q] >= i) { seen[q] = 1; queue[tail++] = q; }
      }
    };
    flood();
    for (let s = 0; s < N; s++) {
      if (seen[s] || labels[s] < i) continue;
      const from = tail;
      seen[s] = 1; queue[tail++] = s;
      flood();
      if (tail - from >= minArea) out.push({ sheet: i, pixels: queue.slice(from, tail) });
    }
  }
  return out;
}

function checkFloating() {
  const box = $('#floatWarn');
  if (!S.depth || $('#style').value !== 'cumulative') { box.classList.add('hidden'); S.floating = null; return; }
  S.floating = findFloating();
  if (!S.floating.length) { box.classList.add('hidden'); return; }
  const sheets = [...new Set(S.floating.map((f) => f.sheet + 1))];
  $('#floatText').textContent = `${S.floating.length} piece${S.floating.length > 1 ? 's' : ''} on sheet${sheets.length > 1 ? 's' : ''} ${sheets.join(', ')} ` +
    `${S.floating.length > 1 ? "don't" : "doesn't"} reach the edge of the picture, so cut from card ${S.floating.length > 1 ? 'they' : 'it'} would come loose. ` +
    'Glue each one to the sheet behind with a foam pad, print on clear sheets instead, or put them on the back sheet.';
  box.classList.remove('hidden');
}

function floatingToBack() {
  if (!S.floating?.length) return;
  pushUndo();
  // moving a piece can cut another loose (a ring around it, say): repeat until none are left
  for (let pass = 0, pieces = S.floating; pass < 6 && pieces.length; pass++) {
    for (const f of pieces) for (const p of f.pixels) S.overrides[p] = 0;
    applyOverrides();
    pieces = findFloating();
  }
  afterEdit();
  setStatus('Moved the loose pieces onto the back sheet. Ctrl+Z to undo.', 'ok');
}

// ───────────────────────── rendering ─────────────────────────
let liveCuts = false; // true while dragging a cut: the GPU thresholds depth directly

function render() {
  if (!S.depth || S.view === '3d' || S.view === 'sheets') return;
  S.gl.render({
    mode: S.view,
    live: liveCuts,
    cuts: S.cuts,
    colors: layerColors(S.n),
    active: S.active,
    isolate: $('#isolate').checked,
  });
}

function renderHist() {
  const c = $('#hist'), dpr = devicePixelRatio || 1;
  const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!S.depth) return;
  const cols = layerColors(S.n);
  const top = 16 * dpr, bh = h - top - 2 * dpr;
  const edges = [0, ...S.cuts, 1];

  for (let i = 0; i < S.n; i++) {
    ctx.fillStyle = css(cols[i]);
    ctx.globalAlpha = i === S.active ? 0.32 : 0.13;
    ctx.fillRect(edges[i] * w, top, (edges[i + 1] - edges[i]) * w, bh);
  }
  ctx.globalAlpha = 1;

  let max = 1;
  for (const v of S.hist) max = Math.max(max, v);
  const bw = w / 256;
  for (let b = 0; b < 256; b++) {
    if (!S.hist[b]) continue;
    const v = (b + 0.5) / 256;
    let L = 0; for (const cut of S.cuts) if (v >= cut) L++;
    const hh = Math.sqrt(S.hist[b] / max) * bh;
    ctx.fillStyle = css(cols[L]);
    ctx.fillRect(b * bw, top + bh - hh, bw + 0.6, hh);
  }

  ctx.font = `${11 * dpr}px system-ui, sans-serif`;
  ctx.fillStyle = '#8b93a3';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left'; ctx.fillText('← far', 2 * dpr, 1 * dpr);
  ctx.textAlign = 'right'; ctx.fillText('near →', w - 2 * dpr, 1 * dpr);

  for (const cut of S.cuts) {
    const x = Math.round(cut * w) + 0.5;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.beginPath(); ctx.arc(x, top, 5 * dpr, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#000a'; ctx.lineWidth = 1 * dpr; ctx.stroke();
  }
}

function renderLayerList() {
  const ul = $('#layerList');
  ul.innerHTML = '';
  if (!S.depth) { ul.innerHTML = '<li class="dim">—</li>'; return; }
  const cols = layerColors(S.n), total = S.W * S.H;
  for (let i = S.n - 1; i >= 0; i--) {
    const li = document.createElement('li');
    li.className = 'layer' + (i === S.active ? ' on' : '');
    const tag = layerTag(i);
    li.innerHTML = `
      <span class="swatch" style="background:${css(cols[i])}"></span>
      <span class="lname">Layer ${i + 1}${tag ? ' · ' + tag : ''}
        <input class="sheetName" placeholder="Name this sheet" maxlength="40" title="Used in the file name, e.g. 03-whale.png">
        <small>${((S.counts[i] / total) * 100).toFixed(1)}% of picture</small></span>
      <button title="Download this layer as PNG">PNG</button>`;
    const nm = li.querySelector('.sheetName');
    nm.value = sheetName(i);
    li.dataset.i = i;
    nm.onclick = (e) => {
      e.stopPropagation();
      if (S.active === i) return;
      selectLayer(i); // re-renders the list: focus the new box
      $(`#layerList li[data-i="${i}"] .sheetName`)?.focus();
    };
    nm.onchange = () => {
      S.names ??= [];
      S.names[i] = nm.value.trim();
      if (S.view === 'sheets') buildSheets();
    };
    li.onclick = () => selectLayer(i);
    li.querySelector('button').onclick = (e) => { e.stopPropagation(); downloadLayer(i); };
    ul.appendChild(li);
  }
}

function selectLayer(i) {
  if (i < 0 || i >= S.n) return;
  S.active = i;
  $$('#sheets .sheet').forEach((t) => t.classList.toggle('on', +t.dataset.i === i));
  renderLayerList();
  renderHist();
  render();
}

// ───────────────────────── views ─────────────────────────
function setView(v) {
  if (touchUI.i >= 0) closeTouch();
  S.view = v;
  $$('#viewTabs button').forEach((b) => b.classList.toggle('on', b.dataset.view === v));
  const has = !!S.source;
  const built = v === '3d' || v === 'sheets';
  S.zoom?.bar.classList.toggle('hidden', !S.source || built);
  $('#view').classList.toggle('hidden', !has || built);
  $('#preview3d').classList.toggle('hidden', !has || v !== '3d');
  $('#sheets').classList.toggle('hidden', !has || v !== 'sheets');
  $('#isolateWrap').classList.toggle('hidden', v !== 'layers');
  $('#spacingWrap').classList.toggle('hidden', v !== '3d');
  $('#view').classList.toggle('paint', v === 'layers');
  $('#brushCursor').classList.add('hidden');
  if (built) schedule3D(0); else render();
}

// ───────────────────────── export layers ─────────────────────────
function exportOptions() {
  return {
    cumulative: $('#style').value === 'cumulative',
    solidBack: $('#solidBack').checked,
    fillHidden: $('#fillHidden').checked,
    cleanEdge: num('cleanEdge'),
    extend: num('extend'),
    texture: $('#texture').checked,
    bleed: num('bleed'),
    border: num('border'),
    feather: num('feather'),
    cutLine: $('#cutLine').checked,
  };
}

/** Build one layer as a full-size RGBA image with transparency. Layer 0 = back. */
function buildLayer(i, o = exportOptions()) {
  const { W, H, labels, rgba } = S;
  const N = W * H;
  const region = new Uint8Array(N);
  const whole = i === 0 && o.solidBack;
  let own = 0, inRegion = 0;
  for (let p = 0; p < N; p++) {
    const L = labels[p];
    if (L === i) own++;
    if (whole || (o.cumulative ? L >= i : L === i)) { region[p] = 1; inRegion++; }
  }
  // "Extend layers behind objects": carry this sheet on behind whatever is in front of it,
  // filled with matching scenery, so a gap doesn't show when the stack is seen from an angle
  if (o.extend > 0 && o.fillHidden && !whole && !o.cumulative && own > 0 && i < S.n - 1) {
    const dOwn = distanceFrom(Uint8Array.from(labels, (L) => (L === i ? 1 : 0)), W, H);
    for (let p = 0; p < N; p++) if (!region[p] && labels[p] > i && dOwn[p] <= o.extend) { region[p] = 1; inRegion++; }
  }
  const out = new ImageData(W, H);
  const px = out.data;
  if (!inRegion) return out;

  // per-sheet touch-ups (Each layer → Touch up): 1 = heal with surrounding scenery, 2 = erase
  const touch = S.touch?.[i] ?? null;
  let anyHeal = false;
  if (touch) for (let p = 0; p < N; p++) if (touch[p] === 1) { anyHeal = true; break; }

  let fill = null, behind = null, healFill = null;
  if (o.fillHidden && own > 0 && own < N) {
    // Fill from this layer's own pixels, but skip a thin rim next to other layers: rim
    // pixels carry blended object-edge colours that would smear glowing outlines into the
    // fill. (Measured on the Paper Whale against the real hidden sky: error 21 → 2.6 near
    // edges, and better than a single most-common colour, which loses the gradient.)
    const own_ = new Uint8Array(N);
    for (let p = 0; p < N; p++) own_[p] = labels[p] === i ? 1 : 0;
    const rim = Math.max(3, Math.round(Math.max(W, H) / 250));
    const fromOthers = distanceFrom(Uint8Array.from(own_, (k) => 1 - k), W, H);
    // "Clean edges behind objects": this layer's own pixels within cleanEdge px of anything
    // in front of it are replaced by the fill too. They sit behind the front layer anyway,
    // and they carry that object's blended edge (a light outline). Edges facing backwards —
    // this layer's own visible outline — are left alone.
    if (o.cleanEdge > 0 && i < S.n - 1) {
      const front = new Uint8Array(N);
      let anyFront = false;
      for (let p = 0; p < N; p++) if (labels[p] > i) { front[p] = 1; anyFront = true; }
      if (anyFront) behind = distanceFrom(front, W, H);
    }
    let core = 0;
    const known = new Uint8Array(N);
    for (let p = 0; p < N; p++) {
      if (own_[p] && fromOthers[p] > rim && (!behind || behind[p] > o.cleanEdge) && !(touch && touch[p] === 1)) { known[p] = 1; core++; }
    }
    // light objects (a moon, a lamp, bright stars) shouldn't bleed their colour into hidden
    // areas: leave pixels much brighter than this layer's typical brightness out of the source
    const texSource = core > 0 ? known.slice() : own_; // texture copier does its own feature filtering
    if (core > 0) {
      const lum = (p) => rgba[p * 4] * 0.299 + rgba[p * 4 + 1] * 0.587 + rgba[p * 4 + 2] * 0.114;
      const h = new Uint32Array(256);
      for (let p = 0; p < N; p++) if (known[p]) h[Math.min(255, lum(p) | 0)]++;
      const pct = (f) => { let acc = 0; for (let v = 0; v < 256; v++) { acc += h[v]; if (acc >= core * f) return v; } return 255; };
      const p50 = pct(0.5), p75 = pct(0.75);
      const limit = p50 + Math.max(40, 4 * (p75 - p50));
      const light = new Uint8Array(N);
      let nLight = 0;
      for (let p = 0; p < N; p++) if (known[p] && lum(p) > limit) { light[p] = 1; nLight++; }
      if (nLight && nLight < core * 0.25) {
        const nearLight = distanceFrom(light, W, H);
        for (let p = 0; p < N; p++) if (known[p] && nearLight[p] <= 3) { known[p] = 0; core--; }
      }
    }
    fill = pushPullFill(rgba, core > 0 ? known : own_, W, H);
    if (o.texture) addTexture(fill, rgba, texSource, W, H, 24, i + 1);
  }

  if (anyHeal) {
    healFill = fill;
    if (!healFill) {
      // no scenery fill for this sheet (e.g. "Original picture"): heal from the rest of the sheet
      const known = new Uint8Array(N);
      for (let p = 0; p < N; p++) known[p] = region[p] && touch[p] !== 1 ? 1 : 0;
      healFill = pushPullFill(rgba, known, W, H);
      if (o.texture) addTexture(healFill, rgba, known, W, H, 24, i + 1);
    }
  }

  const edge = o.bleed + o.border;
  const needDist = inRegion < N && (edge > 0 || o.feather > 0 || o.cutLine);
  const dist = needDist ? distanceFrom(region, W, H) : null;
  const lineW = 2;

  for (let p = 0; p < N; p++) {
    const d = dist ? dist[p] : region[p] ? 0 : Infinity;
    if (d > edge + o.feather) continue;
    let r, g, b, a = 255;
    if (d > o.bleed) {                       // white cutting border
      r = g = b = 255;
    } else if (fill && (labels[p] !== i || (behind && behind[p] <= o.cleanEdge))) { // hidden, bleed or cleaned edge → filled scenery
      r = fill[p * 4]; g = fill[p * 4 + 1]; b = fill[p * 4 + 2];
      // soft seam: across the outer 5 px of the cleaned band, blend from the fill back into
      // the original (that part is far enough from the object to carry no outline)
      if (labels[p] === i && behind) {
        const t = (o.cleanEdge - behind[p]) / 5;
        if (t < 1) {
          const w = t < 0 ? 0 : t;
          r = r * w + rgba[p * 4] * (1 - w); g = g * w + rgba[p * 4 + 1] * (1 - w); b = b * w + rgba[p * 4 + 2] * (1 - w);
        }
      }
    } else {
      r = rgba[p * 4]; g = rgba[p * 4 + 1]; b = rgba[p * 4 + 2];
    }
    if (d > edge) a = Math.round(255 * (1 - (d - edge) / o.feather));
    if (touch && touch[p]) {
      if (touch[p] === 2) a = 0;
      else if (healFill) { r = healFill[p * 4]; g = healFill[p * 4 + 1]; b = healFill[p * 4 + 2]; }
    }
    if (o.cutLine && dist) {
      let onLine;
      if (edge >= lineW) onLine = d > edge - lineW && d <= edge;
      else {                                  // no margin: draw on the inner boundary
        const x = p % W;
        onLine = region[p] && ((x > 0 && !region[p - 1]) || (x < W - 1 && !region[p + 1]) ||
          (p >= W && !region[p - W]) || (p < N - W && !region[p + W]));
      }
      if (onLine) { r = g = b = 30; a = 255; }
    }
    px[p * 4] = r; px[p * 4 + 1] = g; px[p * 4 + 2] = b; px[p * 4 + 3] = a;
  }
  return out;
}

async function getLayers(label = 'Building layers…') {
  if (S.layerCache) return S.layerCache;
  const o = exportOptions(), layers = [];
  for (let i = 0; i < S.n; i++) {
    busy.show(label, `Layer ${i + 1} of ${S.n}`, i / S.n);
    await nextFrame();
    layers.push(buildLayer(i, o));
  }
  busy.hide();
  S.layerCache = layers;
  return layers;
}

// short names that sort back → front, e.g. 01-back.png … 05-front.png (Diorama Viewer stacks by name)
const layerFileName = (i, ext = 'png') => `${pad(i + 1)}-${slug(sheetName(i)) || layerTag(i) || 'middle'}.${ext}`;

async function downloadLayer(i) {
  const layers = await getLayers();
  downloadBlob(await toPng(canvasFromImageData(layers[i])), `${S.name}-${layerFileName(i)}`);
}

function depthCanvas() {
  const img = new ImageData(S.W, S.H);
  for (let p = 0; p < S.depth.length; p++) {
    const v = Math.round(S.depth[p] * 255);
    img.data[p * 4] = img.data[p * 4 + 1] = img.data[p * 4 + 2] = v; img.data[p * 4 + 3] = 255;
  }
  return canvasFromImageData(img);
}

async function downloadZip() {
  const layers = await getLayers();
  const files = [];
  for (let i = 0; i < layers.length; i++) {
    busy.show('Encoding PNGs…', layerFileName(i), i / layers.length);
    const blob = await toPng(canvasFromImageData(layers[i]));
    files.push({ name: `layers/${layerFileName(i)}`, data: new Uint8Array(await blob.arrayBuffer()) });
  }
  busy.show('Packing ZIP…');
  const depthBlob = await toPng(depthCanvas());
  files.push({ name: `${S.name}_depth.png`, data: new Uint8Array(await depthBlob.arrayBuffer()) });
  const notes = [
    `Diorama layers for "${S.name}" — ${S.n} layers, ${S.W}×${S.H} px each.`,
    '',
    `The layers are in the "layers" folder: 01 is the BACK, ${pad(S.n)} is the FRONT.`,
    'To preview them in 3D, select all the files in "layers" and drop them onto Diorama Viewer.',
    '',
    'How to build:',
    '1. Print every layer at exactly the same size (same paper size and scaling) so they line up.',
    '2. Cut each layer out along the edge of its picture (or along the cut line if you added one).',
    '3. Glue each layer to card or foam board for stiffness.',
    '4. Stack them back to front with 3–10 mm spacers (foam-board strips or foam pads) between layers.',
    '   Bigger gaps for layers that are far apart in the scene give a stronger 3D effect.',
    '5. Put the stack in a shadow-box frame and light it from the top or side.',
  ].join('\r\n');
  files.push({ name: 'HOW-TO-BUILD.txt', data: new TextEncoder().encode(notes) });
  downloadBlob(makeZip(files), `${S.name}_diorama_layers.zip`);
  busy.hide();
}

// ───────────────────────── open in Diorama Viewer ─────────────────────────
// Opens the viewer in a new tab (synchronously, inside the click, so it isn't blocked as a
// pop-up), builds the sheets meanwhile, and posts them as PNGs once the viewer says it's
// ready. On GitHub Pages both apps share an origin; locally (or for testing) a ?viewer=
// address can point at another copy.
function viewerUrl() {
  const custom = new URLSearchParams(location.search).get('viewer');
  if (custom && /^https?:\/\//.test(custom)) return new URL(custom);
  return new URL(location.hostname.endsWith('github.io') ? '/diorama-viewer/' : 'https://shirojoufu.github.io/diorama-viewer/', location.href);
}

async function openInViewer() {
  const url = viewerUrl();
  url.searchParams.set('from', 'diorama-slicer');
  const win = window.open(url.href, '_blank');
  if (!win) { setStatus('The browser blocked the new tab. Allow pop-ups for this site, or download the ZIP and drop the layers onto Diorama Viewer.', 'warn'); return; }
  let ready = false, sent = false, files = null;
  const send = () => {
    if (!ready || !files || sent) return;
    sent = true;
    // back to front; file names keep the 01-, 02- order prefix and carry the sheet names
    win.postMessage({ type: 'diorama-layers', title: S.name, files }, url.origin);
    setStatus(`Sent ${files.length} sheets to Diorama Viewer.`, 'ok');
    removeEventListener('message', onMsg);
  };
  const onMsg = (e) => {
    if (e.source === win && e.origin === url.origin && e.data?.type === 'diorama-viewer-ready') { ready = true; send(); }
  };
  addEventListener('message', onMsg);
  // no answer after a few seconds: say so (keep listening a while in case it's just slow)
  setTimeout(() => {
    if (!ready) setStatus("Diorama Viewer hasn't answered. If its tab stays empty, use Download all layers (.zip) and drop the layers onto the viewer instead.", 'warn');
  }, 10000);
  setTimeout(() => removeEventListener('message', onMsg), 120000);
  const layers = await getLayers('Preparing sheets for the viewer…');
  const out = [];
  for (let i = 0; i < layers.length; i++) {
    out.push({ name: layerFileName(i), sheet: sheetName(i) || `Layer ${i + 1}`, blob: await toPng(canvasFromImageData(layers[i])) });
  }
  files = out;
  send();
}

// ───────────────────────── printing and cutting ─────────────────────────
const sheetLabel = (i) => `Sheet ${i + 1} of ${S.n}${sheetName(i) ? ' - ' + sheetName(i) : layerTag(i) ? ' (' + layerTag(i) + ')' : ''}. Stack in number order: 1 at the back.`;

/** One page per sheet at the chosen print size, all at the same scale, with corner marks. */
async function downloadPdf() {
  const layers = await getLayers(), size = $('#printSize').value, L = layout(size, S.W, S.H), pages = [];
  for (let i = 0; i < layers.length; i++) {
    busy.show('Making the PDF…', `Sheet ${i + 1} of ${layers.length}`, i / layers.length);
    await nextFrame();
    const c = document.createElement('canvas');
    c.width = S.W; c.height = S.H;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, S.W, S.H); // see-through parts print as plain paper
    ctx.drawImage(canvasFromImageData(layers[i]), 0, 0);
    const jpeg = new Uint8Array(await (await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92))).arrayBuffer());
    pages.push({ jpeg, w: S.W, h: S.H, label: sheetLabel(i) });
  }
  downloadBlob(makePdf(pages, L, `${S.name} - diorama sheets`), `${S.name}_print_${size}.pdf`);
  busy.hide();
  setStatus(`PDF ready: ${layers.length} pages at ${size.toUpperCase()}, ${Math.round(L.w)} x ${Math.round(L.h)} mm per sheet. Print at 100% ("actual size"), not "fit to page".`, 'ok');
}

/**
 * Images for a cutting machine's Print Then Cut: one PNG per sheet, sized for Cricut's
 * 6.75 × 9.25 in area at 300 dpi, each with a thin frame of the picture's own edge so every
 * sheet has exactly the same outline and they stack square. The machine prints its own
 * registration marks and cuts around the opaque part, see-through holes included.
 */
async function downloadPrintThenCut() {
  const layers = await getLayers(), sz = printThenCutSize(S.W, S.H), files = [];
  const frame = Math.round(PRINT_THEN_CUT.frameMm / 25.4 * PRINT_THEN_CUT.dpi);
  for (let i = 0; i < layers.length; i++) {
    busy.show('Making Print Then Cut images…', `Sheet ${i + 1} of ${layers.length}`, i / layers.length);
    await nextFrame();
    const c = document.createElement('canvas');
    c.width = sz.pxW; c.height = sz.pxH;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(canvasFromImageData(layers[i]), 0, 0, sz.pxW, sz.pxH);
    // the frame: the picture's own edge, on every sheet
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, sz.pxW, sz.pxH);
    ctx.rect(frame, frame, sz.pxW - 2 * frame, sz.pxH - 2 * frame);
    ctx.clip('evenodd');
    ctx.drawImage(S.workCanvas, 0, 0, sz.pxW, sz.pxH);
    ctx.restore();
    const png = new Uint8Array(await (await toPng(c)).arrayBuffer());
    files.push({ name: `print-then-cut/${layerFileName(i)}`, data: pngWithDpi(png, PRINT_THEN_CUT.dpi, crc32) });
  }
  const w = sz.inW.toFixed(2), h = sz.inH.toFixed(2), wmm = (sz.inW * 25.4).toFixed(1), hmm = (sz.inH * 25.4).toFixed(1);
  const notes = [
    `Print Then Cut images for "${S.name}": ${layers.length} sheets, each ${w} x ${h} in (${wmm} x ${hmm} mm) at ${PRINT_THEN_CUT.dpi} dpi.`,
    '01 is the BACK sheet. Every sheet has the same frame around its edge, so they are all exactly the same size and stack square.',
    '',
    'CRICUT DESIGN SPACE',
    '1. Upload each PNG and choose the Print Then Cut image option (keep the see-through background).',
    `2. Unlock the size and set EVERY sheet to exactly ${w} in wide by ${h} in tall. Same size for all, or they won't line up.`,
    '3. Make It: print on card or sticker paper (bleed on is fine), then let the machine read its marks and cut.',
    '',
    'SILHOUETTE STUDIO',
    `1. Open each PNG: it should come in at ${w} x ${h} in (the files say ${PRINT_THEN_CUT.dpi} dpi). If not, set that size.`,
    '2. Turn registration marks on (Page Setup), trace the image including its inner edges so see-through parts are cut out too, print, then cut.',
    '',
    'Menu names differ between versions; these are the usual steps.',
    'Then stack the sheets in number order with foam pads or spacers between them.',
  ].join('\r\n');
  files.push({ name: 'print-then-cut/README.txt', data: new TextEncoder().encode(notes) });
  downloadBlob(makeZip(files), `${S.name}_print_then_cut.zip`);
  busy.hide();
  setStatus(`Print Then Cut images ready: set every sheet to ${w} x ${h} in in Design Space or Silhouette Studio (see README.txt in the ZIP).`, 'ok');
}

/** SVG cut lines for each sheet, in mm, lining up with the PDF pages. */
async function downloadCutFiles() {
  const layers = await getLayers(), size = $('#printSize').value, L = layout(size, S.W, S.H), files = [];
  for (let i = 0; i < layers.length; i++) {
    busy.show('Tracing cut lines…', `Sheet ${i + 1} of ${layers.length}`, i / layers.length);
    await nextFrame();
    const loops = traceOutlines(layers[i].data, S.W, S.H, { minArea: Math.max(30, S.W * S.H * 0.00005) });
    files.push({ name: `cut/${layerFileName(i, 'svg')}`, data: new TextEncoder().encode(sheetSvg(loops, L, sheetLabel(i))) });
  }
  const notes = [
    `Cut lines for "${S.name}": one SVG per sheet, ${size.toUpperCase()} page, ${Math.round(L.w)} x ${Math.round(L.h)} mm picture.`,
    '',
    'The red line is the cut. The black corner marks match the printable PDF made at the same print size,',
    'so you can print the PDF, then cut it on a laser cutter that can line up the print (camera or jig).',
    'Import at 100% scale (the files are in millimetres).',
    '',
    'Using a Cricut or Silhouette? Use "Print Then Cut images" in the app instead: those machines can only',
    'line up with registration marks they print themselves, so this PDF + SVG pair would cut a few mm off.',
    '',
    '01 is the back sheet. Stack in number order with spacers between the sheets.',
  ].join('\r\n');
  files.push({ name: 'cut/README.txt', data: new TextEncoder().encode(notes) });
  downloadBlob(makeZip(files), `${S.name}_cut_files_${size}.zip`);
  busy.hide();
}

// ───────────────────────── save / open a project ─────────────────────────
// A .diorama file is a ZIP (stored) holding the original picture, the depth result, every
// brush/pick edit, every touch-up, sheet names and all settings, so work can be picked up
// later without re-running the model. Format version 1.
const PROJECT_EXT = '.diorama';
const settingEls = () => $$('aside input:not([type=file]):not(.sheetName), aside select');

const bytesOf = (typed) => new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);

async function saveProject() {
  if (!S.source) return;
  busy.show('Saving project…');
  await nextFrame();
  try {
    const c = document.createElement('canvas');
    c.width = S.source.width; c.height = S.source.height;
    c.getContext('2d').drawImage(S.source, 0, 0);
    const picture = new Uint8Array(await (await toPng(c)).arrayBuffer());
    const settings = {};
    for (const el of settingEls()) if (el.id) settings[el.id] = el.type === 'checkbox' ? el.checked : el.value;
    const meta = {
      app: 'diorama-slicer', version: 1, name: S.name, W: S.W, H: S.H, n: S.n, cuts: S.cuts, active: S.active,
      names: S.names ?? [], depth: S.depthSrc ? { w: S.depthSrc.w, h: S.depthSrc.h, label: S.depthSrc.label } : null,
      touch: (S.touch ?? []).map((t) => !!t), settings,
      ui: document.body.classList.contains('simple') ? 'simple' : 'advanced',
    };
    const files = [
      { name: 'project.json', data: new TextEncoder().encode(JSON.stringify(meta, null, 1)) },
      { name: 'picture.png', data: picture },
    ];
    if (S.depthSrc) files.push({ name: 'depth.f32', data: bytesOf(S.depthSrc.data) });
    if (S.overrides) files.push({ name: 'edits.i8', data: bytesOf(S.overrides) });
    (S.touch ?? []).forEach((t, i) => { if (t) files.push({ name: `touch-${i}.u8`, data: t }); });
    downloadBlob(makeZip(files), `${S.name}${PROJECT_EXT}`);
    setStatus(`Saved “${S.name}${PROJECT_EXT}”. Open it later to carry on where you left off.`, 'ok');
  } finally {
    busy.hide();
  }
}

async function openProject(file) {
  busy.show('Opening project…');
  try {
    const zip = readZip(await file.arrayBuffer());
    const meta = JSON.parse(new TextDecoder().decode(zip.get('project.json') ?? new Uint8Array()));
    if (meta.app !== 'diorama-slicer') throw new Error('this is not a Diorama Slicer project');
    // settings first: they decide the working resolution and how layers are cut and exported
    for (const [id, v] of Object.entries(meta.settings ?? {})) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (el.type === 'checkbox') el.checked = !!v; else el.value = v;
      el.dispatchEvent(new Event('input'));
    }
    if (meta.ui) setUiMode(meta.ui);
    S.source = await createImageBitmap(new Blob([zip.get('picture.png')], { type: 'image/png' }));
    S.name = meta.name || file.name.replace(/\.[^.]+$/, '');
    S.overrides = null; S.touch = null; S.history.clear(); S.depthSrc = null;
    S.names = meta.names ?? [];
    setupWorking();
    const N = S.W * S.H, same = meta.W === S.W && meta.H === S.H;
    const ed = zip.get('edits.i8');
    if (ed) {
      const o = new Int8Array(ed.buffer, ed.byteOffset, ed.byteLength).slice();
      S.overrides = same ? o : resampleNearest(o, meta.W, meta.H, S.W, S.H, Int8Array);
    }
    if (!S.overrides || S.overrides.length !== N) S.overrides = new Int8Array(N).fill(-1);
    S.touch = (meta.touch ?? []).map((has, i) => {
      const t = has && zip.get(`touch-${i}.u8`);
      return t ? (same ? t : resampleNearest(t, meta.W, meta.H, S.W, S.H, Uint8Array)) : null;
    });
    S.gl.setOverrides(S.overrides);
    const dz = zip.get('depth.f32');
    S.depthSrc = dz && meta.depth
      ? { data: new Float32Array(dz.buffer.slice(dz.byteOffset, dz.byteOffset + dz.byteLength)), w: meta.depth.w, h: meta.depth.h, label: meta.depth.label }
      : { data: new Float32Array([0]), w: 1, h: 1, label: 'none' };
    S.n = meta.n ?? num('count');
    S.active = Math.min(meta.active ?? 0, S.n - 1);
    prepareDepth();
    S.cuts = meta.cuts?.length === S.n - 1 ? meta.cuts : kmeansCuts(S.hist, S.n);
    $('#drop').classList.add('hidden');
    enablePictureButtons();
    const blank = $('#startFrom').value === 'blank';
    $('#depthCuts').classList.toggle('hidden', blank);
    $('#hist').classList.toggle('hidden', blank);
    setView(S.view === '3d' ? 'layers' : S.view);
    relabel();
    showSuggestion();
    updateEditButtons();
    setStatus(`Opened project “${S.name}”.`, 'ok');
  } catch (err) {
    console.error(err);
    setStatus('Could not open that project: ' + (err.message || err), 'warn');
  } finally {
    busy.hide();
  }
}

// ───────────────────────── 3D preview ─────────────────────────
let t3d = 0;
function schedule3D(delay = 350) {
  clearTimeout(t3d);
  t3d = setTimeout(build3D, delay);
}

/** "Each layer" view: every export layer on its own tile, back to front. */
async function buildSheets() {
  if (S.view !== 'sheets' || !S.depth) return;
  const layers = await getLayers('Building layer previews…');
  if (S.view !== 'sheets') return;
  const grid = $('#sheets');
  grid.innerHTML = '';
  const cols = layerColors(S.n), total = S.W * S.H;
  const ps = Math.min(1, 520 / Math.max(S.W, S.H));
  layers.forEach((img, i) => {
    const tile = document.createElement('div');
    tile.className = 'sheet' + (i === S.active ? ' on' : '');
    tile.dataset.i = i;
    const c = document.createElement('canvas');
    c.width = Math.round(S.W * ps); c.height = Math.round(S.H * ps);
    c.getContext('2d').drawImage(canvasFromImageData(img), 0, 0, c.width, c.height);
    const box = document.createElement('div');
    box.className = 'img';
    box.appendChild(c);
    const cap = document.createElement('div');
    cap.className = 'cap';
    cap.innerHTML = `<span class="swatch" style="background:${css(cols[i])}"></span>
      <span class="lname">${layerFileName(i)}<small>${((S.counts[i] / total) * 100).toFixed(1)}% of picture</small></span>
      <button class="touchBtn" title="Clean up marks on this sheet: heal them with the surrounding scenery, or erase them">Touch up</button>
      <button class="pngBtn" title="Download this layer as PNG">PNG</button>`;
    cap.querySelector('.pngBtn').onclick = (e) => { e.stopPropagation(); downloadLayer(i); };
    cap.querySelector('.touchBtn').onclick = (e) => { e.stopPropagation(); openTouch(i); };
    if (S.touch?.[i]?.some((v) => v)) cap.querySelector('.touchBtn').textContent = 'Touch up ✓';
    tile.append(box, cap);
    tile.onclick = () => selectLayer(i);
    grid.appendChild(tile);
  });
}

// ───────────────────────── simple / advanced ─────────────────────────
// Simple hides the fine-tuning controls (marked class="adv" in the page); the choice is remembered.
const UI_KEY = 'diorama-slicer.ui';
function setUiMode(mode) {
  document.body.classList.toggle('simple', mode === 'simple');
  $$('#uiMode button').forEach((b) => b.classList.toggle('on', b.dataset.ui === mode));
  try { localStorage.setItem(UI_KEY, mode); } catch { /* storage blocked */ }
  requestAnimationFrame(() => { renderHist(); if (touchUI.i >= 0) fitTouch(); });
}
function bindUiMode() {
  let mode = 'simple';
  try { mode = localStorage.getItem(UI_KEY) || 'simple'; } catch { /* storage blocked */ }
  $$('#uiMode button').forEach((b) => (b.onclick = () => setUiMode(b.dataset.ui)));
  setUiMode(mode);
}

// ───────────────────────── touch up one sheet ─────────────────────────
// Paint over leftover marks on a single exported sheet: Heal replaces them with the
// surrounding scenery (same fill and texture as hidden areas), Erase makes them
// transparent, Restore undoes either. Stored per sheet in S.touch and applied by buildLayer.
const touchUI = { i: -1, mode: 1, down: false, last: null, hist: new History(20), stroke: null };

/** Erase can move what's erased onto another layer instead of deleting it: -1 = delete. */
function eraseTarget() { return touchUI.mode === 2 ? +$('#touchTo').value : -1; }

function fillTouchTargets(i) {
  const sel = $('#touchTo');
  sel.innerHTML = '';
  const add = (v, t) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.appendChild(o); };
  // nearest layers first: the one behind, then the one in front, then the rest
  const order = [i - 1, i + 1, ...Array.from({ length: S.n }, (_, k) => k)].filter((k, n, a) => k >= 0 && k < S.n && k !== i && a.indexOf(k) === n);
  for (const k of order) add(k, `Move to layer ${k + 1}${k === 0 ? ' (back)' : k === S.n - 1 ? ' (front)' : ''}${k === i - 1 ? ', the one behind' : k === i + 1 ? ', the one in front' : ''}`);
  add(-1, 'Delete it (nowhere)');
  sel.value = order.length ? order[0] : -1;
}

function syncTouchMode() {
  const sel = $('#touchSelect').value;
  $('#touchToWrap').classList.toggle('hidden', touchUI.mode !== 2);
  $('#touchTolWrap').classList.toggle('hidden', sel !== 'colour');
  $('#touchSizeWrap').classList.toggle('hidden', sel !== 'brush');
  $('#touchStage').classList.toggle('select', sel !== 'brush');
  if (sel !== 'brush') $('#touchCursor').classList.add('hidden');
}

function openTouch(i) {
  touchUI.zoom ??= new Zoom($('#touchWrap'), $('#touchStage'), () => $('#touchCursor').classList.add('hidden'));
  touchUI.zoom.reset();
  S.touch ??= [];
  S.touch[i] ??= new Uint8Array(S.W * S.H);
  Object.assign(touchUI, { i, hist: new History(20), down: false });
  $('#touchTitle').textContent = `Touch up ${layerFileName(i)}`;
  fillTouchTargets(i);
  syncTouchMode();
  $('#sheets').classList.add('hidden');
  $('#touch').classList.remove('hidden');
  const c = $('#touchCanvas'), m = $('#touchMask'), u = $('#touchUnder');
  c.width = m.width = u.width = S.W; c.height = m.height = u.height = S.H;
  u.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(S.rgba), S.W, S.H), 0, 0);
  touchUI.ai = null;
  fitTouch();
  drawTouch();
}

function closeTouch() {
  const i = touchUI.i;
  touchUI.i = -1;
  $('#touch').classList.add('hidden');
  $('#touchCursor').classList.add('hidden');
  if (S.touch && i >= 0 && !S.touch[i].some((v) => v)) S.touch[i] = null;
  if (S.view === 'sheets') { $('#sheets').classList.remove('hidden'); buildSheets(); }
}

function fitTouch() {
  const box = $('#touchStage').getBoundingClientRect(), wrap = $('#touchWrap');
  const k = Math.min(box.width / S.W, box.height / S.H);
  wrap.style.width = `${Math.floor(S.W * k)}px`;
  wrap.style.height = `${Math.floor(S.H * k)}px`;
}

async function drawTouch() {
  const i = touchUI.i;
  if (i < 0) return;
  const img = S.layerCache?.[i] ?? buildLayer(i);
  $('#touchCanvas').getContext('2d').putImageData(img, 0, 0);
  $('#touchMask').getContext('2d').clearRect(0, 0, S.W, S.H);
  const n = S.touch[i].reduce((a, v) => a + (v ? 1 : 0), 0);
  $('#touchUndo').disabled = !touchUI.hist.length;
  $('#touchInfo').textContent = n ? `${((n / (S.W * S.H)) * 100).toFixed(2)}% of this sheet touched up.` : 'Paint over any mark you want gone.';
}

function touchPoint(e) {
  const r = $('#touchWrap').getBoundingClientRect(), s = S.W / r.width;
  return { x: (e.clientX - r.left) * s, y: (e.clientY - r.top) * s, s };
}

function touchStamp(x, y, rad) {
  // moving to another layer collects the stroke first and applies it on release
  const moving = eraseTarget() >= 0;
  const mask = moving ? touchUI.stroke : S.touch[touchUI.i], v = moving ? 1 : touchUI.mode, W = S.W, H = S.H;
  const x0 = Math.max(0, Math.floor(x - rad)), x1 = Math.min(W - 1, Math.ceil(x + rad));
  const y0 = Math.max(0, Math.floor(y - rad)), y1 = Math.min(H - 1, Math.ceil(y + rad));
  for (let yy = y0; yy <= y1; yy++) for (let xx = x0; xx <= x1; xx++) {
    if ((xx - x) ** 2 + (yy - y) ** 2 <= rad * rad) mask[yy * W + xx] = v;
  }
  const ctx = $('#touchMask').getContext('2d');
  ctx.fillStyle = moving ? '#e0c341' : ['#3ddc84', '#4da3ff', '#ff4d4d'][v];
  ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill();
}

// ── Touch up by selection: pick objects on the whole picture, change only this sheet ──
function touchImagePt(cx, cy) {
  const r = $('#touchWrap').getBoundingClientRect(), s = S.W / r.width;
  const x = Math.floor((cx - r.left) * s), y = Math.floor((cy - r.top) * s);
  return x < 0 || y < 0 || x >= S.W || y >= S.H ? null : { x, y, s };
}

/** Apply the current tool to a selected area: move it to another layer, or heal/delete/restore it on this sheet. */
async function touchApplyMask(mask, what) {
  const i = touchUI.i, N = S.W * S.H, to = eraseTarget();
  let n = 0;
  if (to >= 0) {
    pushUndo();
    for (let p = 0; p < N; p++) if (mask[p] && S.labels[p] === i) { S.overrides[p] = to; n++; }
    if (!n) {
      S.history.drop(); updateEditButtons();
      $('#touchMask').getContext('2d').clearRect(0, 0, S.W, S.H);
      $('#touchInfo').textContent = `${what}, but none of it is on this sheet.`;
      return;
    }
    touchUI.hist.mark(S.touch[i], 'move');
    afterEdit();
    $('#touchInfo').textContent = `${what}: moved ${((n / N) * 100).toFixed(2)}% of the picture to layer ${to + 1}.`;
    await touchRebuild(true);
    return;
  }
  touchUI.hist.push(S.touch[i]);
  const v = touchUI.mode;
  for (let p = 0; p < N; p++) if (mask[p]) { S.touch[i][p] = v; n++; }
  await touchRebuild();
  $('#touchInfo').textContent = `${what}: ${['restored', 'healed', 'deleted'][v]} ${((n / N) * 100).toFixed(2)}% of the picture on this sheet.`;
}

function touchShowSel(acc) {
  const ctx = $('#touchMask').getContext('2d'), img = ctx.createImageData(S.W, S.H), d = img.data;
  for (let p = 0; p < acc.length; p++) if (acc[p]) { d[p * 4] = 224; d[p * 4 + 1] = 195; d[p * 4 + 2] = 65; d[p * 4 + 3] = 255; }
  ctx.putImageData(img, 0, 0);
}

function touchSelStart(e) {
  touchUI.sel = { start: e, moved: false, last: { x: e.clientX, y: e.clientY }, acc: null, grow: null, pts: [], objects: 0, raf: 0 };
}

function touchSelVisit(cx, cy) {
  const sel = touchUI.sel, pt = touchImagePt(cx, cy);
  if (!pt) return;
  if (!sel.acc) { // AI: a point every ~20 screen px, and a trail
    const prev = sel.pts[sel.pts.length - 1];
    if (!prev || Math.hypot(cx - prev.cx, cy - prev.cy) >= 20) sel.pts.push({ x: pt.x, y: pt.y, cx, cy });
    const ctx = $('#touchMask').getContext('2d');
    ctx.fillStyle = '#e0c341';
    ctx.beginPath(); ctx.arc(pt.x, pt.y, 4 * pt.s, 0, Math.PI * 2); ctx.fill();
    return;
  }
  const p = pt.y * S.W + pt.x;
  if (sel.acc[p]) return;
  if (sel.grow(p, num('touchTol'), sel.acc) > 0) sel.objects++;
  sel.raf ||= requestAnimationFrame(() => { sel.raf = 0; if (touchUI.sel === sel) touchShowSel(sel.acc); });
}

function touchSelMove(e) {
  const sel = touchUI.sel;
  if (!sel.moved) {
    if (Math.hypot(e.clientX - sel.start.clientX, e.clientY - sel.start.clientY) < 5) return;
    sel.moved = true;
    if ($('#touchSelect').value === 'colour') {
      sel.acc = new Uint8Array(S.W * S.H);
      sel.grow = makeGrower(colourChannels(), S.W, S.H, Math.round(S.W * S.H * 0.15));
    }
    touchSelVisit(sel.start.clientX, sel.start.clientY);
  }
  const steps = Math.max(1, Math.ceil(Math.hypot(e.clientX - sel.last.x, e.clientY - sel.last.y) / 3));
  for (let k = 1; k <= steps; k++) touchSelVisit(sel.last.x + (e.clientX - sel.last.x) * k / steps, sel.last.y + (e.clientY - sel.last.y) * k / steps);
  sel.last = { x: e.clientX, y: e.clientY };
}

async function touchSelEnd() {
  const sel = touchUI.sel;
  touchUI.sel = null;
  if (!sel) return;
  const N = S.W * S.H, hole = Math.round(N * 0.02), byAI = $('#touchSelect').value === 'ai';
  let mask = null, what;
  if (!sel.moved) {
    const pt = touchImagePt(sel.start.clientX, sel.start.clientY);
    if (!pt) return;
    const seed = pt.y * S.W + pt.x;
    if (!byAI) {
      if (sel.start.shiftKey) {
        const r = pickSimilar(colourChannels(), S.W, S.H, seed, num('touchTol'), hole);
        mask = r.mask; what = `Picked ${r.found} matching object${r.found === 1 ? '' : 's'}`;
      } else { mask = pickObject(colourChannels(), S.W, S.H, seed, num('touchTol'), hole); what = 'Picked an object'; }
    } else {
      // same spot again → next outline (smaller/larger), like Pick object's AI outline
      const a = touchUI.ai;
      if (a && a.masks.length > 1 && Math.hypot(pt.x - a.x, pt.y - a.y) <= 6 * pt.s && touchUI.hist.length) {
        touchUndo();
        a.idx = (a.idx + 1) % a.masks.length;
      } else {
        const res = await samOutlines([[pt.x, pt.y]]);
        if (!res || !res.masks.length) { $('#touchInfo').textContent = res ? 'No outline found there.' : 'AI outline is not available.'; return; }
        let best = 0;
        res.scores.forEach((sc, k) => { if (sc > res.scores[best]) best = k; });
        touchUI.ai = { x: pt.x, y: pt.y, masks: res.masks, idx: best };
      }
      mask = touchUI.ai.masks[touchUI.ai.idx];
      what = `AI outline ${touchUI.ai.idx + 1} of ${touchUI.ai.masks.length} (click again for another)`;
    }
  } else if (sel.acc) {
    fillHoles(sel.acc, S.W, S.H, hole);
    mask = sel.acc;
    what = `Picked ${sel.objects} object${sel.objects === 1 ? '' : 's'} along the stroke`;
  } else {
    const pts = sel.pts.length <= 10 ? sel.pts : Array.from({ length: 10 }, (_, k) => sel.pts[Math.round(k * (sel.pts.length - 1) / 9)]);
    if (!pts.length) return;
    const res = await samOutlines(pts.map((q) => [q.x, q.y]));
    if (!res || !res.masks.length) { $('#touchMask').getContext('2d').clearRect(0, 0, S.W, S.H); $('#touchInfo').textContent = res ? 'No outline found along that stroke.' : 'AI outline is not available.'; return; }
    let best = 0;
    res.scores.forEach((sc, k) => { if (sc > res.scores[best]) best = k; });
    mask = res.masks[best];
    touchUI.ai = null;
    what = `AI outline from ${pts.length} points`;
  }
  if (!sel.moved && !byAI) touchUI.ai = null;
  await touchApplyMask(mask, what);
}

function touchMove(e) {
  if (touchUI.sel) { touchSelMove(e); return; }
  if ($('#touchSelect').value !== 'brush') return;
  const cur = $('#touchCursor'), st = $('#touchStage').getBoundingClientRect(), size = num('touchSize');
  cur.classList.remove('hidden');
  cur.style.left = `${e.clientX - st.left}px`; cur.style.top = `${e.clientY - st.top}px`;
  cur.style.width = cur.style.height = `${size}px`;
  if (!touchUI.down) return;
  const p = touchPoint(e), rad = (size / 2) * p.s, last = touchUI.last ?? p;
  const steps = Math.max(1, Math.ceil(Math.hypot(p.x - last.x, p.y - last.y) / Math.max(1, rad / 3)));
  for (let k = 1; k <= steps; k++) touchStamp(last.x + (p.x - last.x) * k / steps, last.y + (p.y - last.y) * k / steps, rad);
  touchUI.last = p;
}

async function touchEnd() {
  if (!touchUI.down) return;
  touchUI.down = false;
  touchUI.last = null;
  const to = eraseTarget();
  if (to >= 0 && touchUI.stroke) {
    // move this sheet's own pixels under the stroke onto the chosen layer (like Pick object)
    const i = touchUI.i, st = touchUI.stroke, N = S.W * S.H;
    touchUI.stroke = null;
    let n = 0;
    pushUndo();
    for (let p = 0; p < N; p++) if (st[p] && S.labels[p] === i) { S.overrides[p] = to; n++; }
    if (!n) { S.history.drop(); updateEditButtons(); touchUI.hist.drop(); $('#touchMask').getContext('2d').clearRect(0, 0, S.W, S.H); return; }
    afterEdit(); // relabels; every sheet is rebuilt
    $('#touchInfo').textContent = `Moved ${((n / N) * 100).toFixed(2)}% of the picture to layer ${to + 1}.`;
    await touchRebuild(true);
    return;
  }
  await touchRebuild();
}

async function touchRebuild(keepInfo = false) {
  busy.show('Updating sheet…');
  await nextFrame();
  const img = buildLayer(touchUI.i);
  if (S.layerCache) S.layerCache[touchUI.i] = img;
  busy.hide();
  const info = $('#touchInfo').textContent;
  await drawTouch();
  if (keepInfo) $('#touchInfo').textContent = info;
}

function touchKey(e) {
  const sz = $('#touchSize');
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); touchUndo(); }
  else if (e.key === 'Escape') closeTouch();
  else if (e.key === '[') { sz.value = Math.max(4, num('touchSize') * 0.8); sz.dispatchEvent(new Event('input')); }
  else if (e.key === ']') { sz.value = Math.min(300, num('touchSize') * 1.25); sz.dispatchEvent(new Event('input')); }
}

function touchUndo() {
  if (!touchUI.hist.length) return;
  // a move to another layer is recorded in the main history; heal/erase in this sheet's own
  if (touchUI.hist.undo(S.touch[touchUI.i]) === 'move') undo();
  touchRebuild();
}

/** Two fingers turned a stroke into a pinch: drop the stroke the first finger started. */
function cancelStroke() {
  if (brush.down) { brush.down = false; undo(); }
  if (pickDrag.down) { pickDrag.down = false; $('#pickTrail').classList.add('hidden'); if (pickDrag.acc) { pickDrag.acc = null; undo(); } }
  if (touchUI.down) { touchUI.down = false; touchUI.last = null; touchUI.stroke = null; if (touchUI.hist.peek() === 'move') touchUI.hist.drop(); else touchUI.hist.undo(S.touch[touchUI.i]); drawTouch(); }
  if (touchUI.sel) { touchUI.sel = null; $('#touchMask').getContext('2d').clearRect(0, 0, S.W, S.H); }
}

function bindTouch() {
  const stage = $('#touchStage');
  stage.addEventListener('zoomgesture', cancelStroke);
  stage.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || touchUI.i < 0) return;
    stage.setPointerCapture(e.pointerId);
    if ($('#touchSelect').value !== 'brush') { touchSelStart(e); return; }
    if (eraseTarget() >= 0) { touchUI.stroke = new Uint8Array(S.W * S.H); touchUI.hist.mark(S.touch[touchUI.i], 'move'); }
    else touchUI.hist.push(S.touch[touchUI.i]);
    touchUI.down = true;
    touchUI.last = null;
    touchMove(e);
  });
  stage.addEventListener('pointermove', touchMove);
  const up = () => (touchUI.sel ? touchSelEnd() : touchEnd());
  stage.addEventListener('pointerup', up);
  stage.addEventListener('pointercancel', up);
  $('#touchSelect').onchange = () => { touchUI.ai = null; syncTouchMode(); };
  $('#touchUnderOp').addEventListener('input', () => { $('#touchUnder').style.opacity = num('touchUnderOp') / 100; });
  stage.addEventListener('pointerleave', () => $('#touchCursor').classList.add('hidden'));
  $$('#touchMode button').forEach((b) => (b.onclick = () => {
    touchUI.mode = +b.dataset.mode;
    $$('#touchMode button').forEach((x) => x.classList.toggle('on', x === b));
    syncTouchMode();
  }));
  $('#touchUndo').onclick = touchUndo;
  $('#touchDone').onclick = closeTouch;
  $('#touchClear').onclick = () => {
    if (!S.touch[touchUI.i].some((v) => v)) return;
    touchUI.hist.push(S.touch[touchUI.i]);
    S.touch[touchUI.i].fill(0);
    touchRebuild();
  };
  addEventListener('resize', () => { if (touchUI.i >= 0) fitTouch(); });
}

async function build3D() {
  if (S.view === 'sheets') return buildSheets();
  if (S.view !== '3d' || !S.depth) return;
  const layers = await getLayers('Building 3D preview…');
  if (S.view !== '3d') return;
  const scene = $('#scene');
  scene.innerHTML = '';
  const vp = $('#viewport').getBoundingClientRect();
  const s = Math.min((vp.width * 0.72) / S.W, (vp.height * 0.72) / S.H);
  scene.style.width = `${S.W * s}px`;
  scene.style.height = `${S.H * s}px`;
  const ps = Math.min(1, 1400 / Math.max(S.W, S.H));
  for (const img of layers) {
    const full = canvasFromImageData(img);
    const c = document.createElement('canvas');
    c.width = Math.round(S.W * ps); c.height = Math.round(S.H * ps);
    c.getContext('2d').drawImage(full, 0, 0, c.width, c.height);
    scene.appendChild(c);
  }
  position3D();
}

const rot = { x: -8, y: 18 };
function position3D() {
  const sp = num('spacing');
  const cs = $$('#scene canvas');
  cs.forEach((c, i) => { c.style.transform = `translateZ(${(i - (cs.length - 1) / 2) * sp}px)`; });
  $('#scene').style.transform = `rotateX(${rot.x}deg) rotateY(${rot.y}deg)`;
}

// ───────────────────────── brush ─────────────────────────
const brush = { down: false, last: null, dirty: null };

function viewScale() {
  const r = $('#view').getBoundingClientRect();
  return { r, s: S.W / r.width };
}

function stamp(cx, cy, radius) {
  const { W, H, overrides, labels, base } = S;
  const value = S.brushMode === 'paint' ? S.active : -1;
  const x0 = Math.max(0, Math.floor(cx - radius)), x1 = Math.min(W - 1, Math.ceil(cx + radius));
  const y0 = Math.max(0, Math.floor(cy - radius)), y1 = Math.min(H - 1, Math.ceil(cy + radius));
  const r2 = radius * radius;
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy > r2) continue;
      const p = y * W + x;
      overrides[p] = value;
      labels[p] = value >= 0 ? value : base[p];
    }
  }
}

function paintTo(e) {
  const { r, s } = viewScale();
  const x = (e.clientX - r.left) * s, y = (e.clientY - r.top) * s;
  const radius = (num('brushSize') / 2) * s;
  const prev = brush.last ?? { x, y };
  const dist = Math.hypot(x - prev.x, y - prev.y);
  const steps = Math.max(1, Math.ceil(dist / Math.max(1, radius * 0.3)));
  for (let k = 1; k <= steps; k++) stamp(prev.x + ((x - prev.x) * k) / steps, prev.y + ((y - prev.y) * k) / steps, radius);
  brush.last = { x, y };
  if (!brush.raf) brush.raf = requestAnimationFrame(() => {
    brush.raf = 0;
    S.gl.setLabels(S.labels);
    render();
  });
}

/** Lightly blurred colour channels, shared by the object picker and auto-pick. */
function colourChannels() {
  if (!S.col) {
    const N = S.W * S.H;
    S.col = [0, 1, 2].map((c) => {
      const a = new Float32Array(N);
      for (let p = 0; p < N; p++) a[p] = S.rgba[p * 4 + c];
      return boxBlur(a, S.W, S.H, 1);
    });
  }
  return S.col;
}

/** One click: select the object under the pointer by colour and move it onto the selected layer. */
function pickAt(e) {
  const { r, s } = viewScale();
  const x = Math.floor((e.clientX - r.left) * s), y = Math.floor((e.clientY - r.top) * s);
  if (x < 0 || y < 0 || x >= S.W || y >= S.H) return;
  if ($('#pickBy').value === 'ai' && !e.shiftKey) { aiPickAt(x, y, 6 * s); return; }
  const N = S.W * S.H, seed = y * S.W + x, hole = Math.round(N * 0.02);
  let mask, found = 1;
  if (e.shiftKey) ({ mask, found } = pickSimilar(colourChannels(), S.W, S.H, seed, num('pickTol'), hole));
  else mask = pickObject(colourChannels(), S.W, S.H, seed, num('pickTol'), hole);
  pushUndo();
  let n = 0;
  for (let p = 0; p < N; p++) if (mask[p]) { S.overrides[p] = S.active; n++; }
  afterEdit();
  $('#pickStatus').textContent = (found > 1 ? `Picked ${found} matching objects: moved ` : 'Moved ') +
    `${((n / N) * 100).toFixed(1)}% of the picture onto layer ${S.active + 1}.` +
    (e.shiftKey ? '' : ' Shift-click to pick every object of this colour.') + ' Ctrl+Z to undo.';
}

/** AI pick: Segment Anything outlines, largest first; clicking the same spot again steps to the next smaller one. */
const aiPick = { x: -1e9, y: -1e9, idx: 0, masks: null, busy: false };
/** Ask Segment Anything for outlines of the object at these points, with download/progress UI. */
async function samOutlines(points) {
  if (aiPick.busy) return null;
  if (!segmentLoaded() && !(await askModels({ force: true }))) {
    $('#pickStatus').textContent = 'AI outline needs the Segment Anything model (40 MB). Pick by colour works without it.';
    return null;
  }
  aiPick.busy = true;
  const files = new Map();
  busy.show('Loading Segment Anything…', 'First use downloads the model (cached afterwards).', null);
  try {
    return await outlinesFor(S.rgba, S.W, S.H, S.imageKey, points, (e) => {
      if (e.status === 'progress' && e.total) {
        const m = downloadMeter(files, e);
        busy.show('Downloading Segment Anything…', m.text, m.loaded / m.total);
      } else if (e.status === 'analysing') {
        busy.show('Analysing the picture for outlines…', 'Only needed once per picture.', null);
      }
    });
  } catch (err) {
    console.error(err);
    $('#pickStatus').textContent = 'AI outline is not available here (' + (err.message || err) + '). Pick by colour still works.';
    return null;
  } finally {
    busy.hide();
    aiPick.busy = false;
  }
}

async function aiPickAt(x, y, near) {
  if (aiPick.busy) return;
  const N = S.W * S.H;
  const again = aiPick.masks && aiPick.masks.length > 1 && Math.hypot(x - aiPick.x, y - aiPick.y) <= near;
  if (again) {
    undo();
    aiPick.idx = (aiPick.idx + 1) % aiPick.masks.length;
  } else {
    const res = await samOutlines([[x, y]]);
    if (!res) return;
    Object.assign(aiPick, { x, y, idx: 0, masks: res.masks });
    if (!aiPick.masks.length) { $('#pickStatus').textContent = 'No outline found there.'; return; }
  }
  const mask = aiPick.masks[aiPick.idx];
  pushUndo();
  let n = 0;
  for (let p = 0; p < N; p++) if (mask[p]) { S.overrides[p] = S.active; n++; }
  afterEdit();
  const k = aiPick.masks.length;
  $('#pickStatus').textContent = `AI outline ${aiPick.idx + 1} of ${k}: moved ${((n / N) * 100).toFixed(1)}% of the picture onto layer ${S.active + 1}.` +
    (k > 1 ? ' Click the same spot again for a ' + (aiPick.idx + 1 < k ? 'smaller' : 'larger') + ' outline.' : '') + ' Ctrl+Z to undo.';
}

// ── Drag to pick: every object the stroke passes over goes onto the selected layer ──
// A click (no movement) is an ordinary pick. Colour: each object is grown as the pointer
// reaches it, shown live. AI outline: the stroke's points become one Segment Anything prompt.
const pickDrag = { down: false, moved: false, startEv: null, last: null, acc: null, grow: null, objects: 0, pts: [], raf: 0 };

function toImage(cx, cy) {
  const { r, s } = viewScale();
  const x = Math.floor((cx - r.left) * s), y = Math.floor((cy - r.top) * s);
  return x < 0 || y < 0 || x >= S.W || y >= S.H ? null : { x, y };
}

function trail(cx, cy, reset) {
  const svg = $('#pickTrail'), line = svg.firstElementChild;
  const vp = $('#viewport').getBoundingClientRect();
  if (reset) line.setAttribute('points', '');
  line.setAttribute('points', `${line.getAttribute('points') || ''} ${cx - vp.left},${cy - vp.top}`.trim());
  svg.classList.toggle('hidden', !cx && !cy);
}

function pickDragStart(e) {
  Object.assign(pickDrag, { down: true, moved: false, startEv: e, last: { x: e.clientX, y: e.clientY }, acc: null, objects: 0, pts: [], skipped: false });
  $('#view').setPointerCapture(e.pointerId);
}

function pickDragMove(e) {
  const d = pickDrag;
  if (!d.down) return;
  if (!d.moved) {
    if (Math.hypot(e.clientX - d.startEv.clientX, e.clientY - d.startEv.clientY) < 5) return;
    d.moved = true;
    trail(d.startEv.clientX, d.startEv.clientY, true);
    if ($('#pickBy').value !== 'ai') {
      pushUndo();
      d.acc = new Uint8Array(S.W * S.H);
      d.grow = makeGrower(colourChannels(), S.W, S.H, Math.round(S.W * S.H * 0.15));
    }
    pickDragVisit(d.startEv.clientX, d.startEv.clientY);
  }
  // walk the segment in small steps so fast strokes don't skip objects
  const steps = Math.max(1, Math.ceil(Math.hypot(e.clientX - d.last.x, e.clientY - d.last.y) / 3));
  for (let k = 1; k <= steps; k++) pickDragVisit(d.last.x + (e.clientX - d.last.x) * k / steps, d.last.y + (e.clientY - d.last.y) * k / steps);
  d.last = { x: e.clientX, y: e.clientY };
  trail(e.clientX, e.clientY);
}

function pickDragVisit(cx, cy) {
  const d = pickDrag, pt = toImage(cx, cy);
  if (!pt) return;
  if (!d.acc) { // AI: keep a point every ~20 screen px
    const prev = d.pts[d.pts.length - 1];
    if (!prev || Math.hypot(cx - prev.cx, cy - prev.cy) >= 20) d.pts.push({ ...pt, cx, cy });
    return;
  }
  const p = pt.y * S.W + pt.x;
  if (d.acc[p]) return;
  const got = d.grow(p, num('pickTol'), d.acc);
  if (got > 0) d.objects++; else if (got < 0) d.skipped = true;
  d.raf ||= requestAnimationFrame(() => { // live preview, at most once a frame
    d.raf = 0;
    if (!d.acc) return;
    for (let q = 0; q < d.acc.length; q++) if (d.acc[q]) S.overrides[q] = S.active;
    S.gl.setOverrides(S.overrides); applyOverrides(); S.gl.setLabels(S.labels); render();
  });
}

async function pickDragEnd() {
  const d = pickDrag;
  if (!d.down) return;
  d.down = false;
  $('#pickTrail').classList.add('hidden');
  if (!d.moved) { pickAt(d.startEv); return; }
  const N = S.W * S.H;
  let mask = d.acc, what;
  if (mask) {
    fillHoles(mask, S.W, S.H, Math.round(N * 0.02));
    what = `Picked ${d.objects} object${d.objects === 1 ? '' : 's'} along the stroke` + (d.skipped ? ' (skipped the large background it crossed)' : '');
  } else {
    // AI: points spread evenly along the stroke (the model takes a handful best)
    const pts = d.pts.length <= 10 ? d.pts : Array.from({ length: 10 }, (_, k) => d.pts[Math.round(k * (d.pts.length - 1) / 9)]);
    if (!pts.length) return;
    const res = await samOutlines(pts.map((q) => [q.x, q.y]));
    if (!res || !res.masks.length) { if (res) $('#pickStatus').textContent = 'No outline found along that stroke.'; return; }
    let best = 0;
    res.scores.forEach((sc, k) => { if (sc > res.scores[best]) best = k; });
    mask = res.masks[best];
    aiPick.masks = null;
    pushUndo();
    what = `AI outline from ${pts.length} points along the stroke`;
  }
  let n = 0;
  for (let p = 0; p < N; p++) if (mask[p]) { S.overrides[p] = S.active; n++; }
  d.acc = null;
  afterEdit();
  $('#pickStatus').textContent = `${what}: moved ${((n / N) * 100).toFixed(1)}% of the picture onto layer ${S.active + 1}. Ctrl+Z to undo.`;
}

function moveCursor(e) {
  const cur = $('#brushCursor');
  if (S.view !== 'layers' || !S.depth || S.brushMode === 'pick') { cur.classList.add('hidden'); return; }
  const vp = $('#viewport').getBoundingClientRect();
  const size = num('brushSize');
  cur.classList.remove('hidden');
  cur.style.left = `${e.clientX - vp.left}px`;
  cur.style.top = `${e.clientY - vp.top}px`;
  cur.style.width = cur.style.height = `${size}px`;
}

function pushUndo() {
  S.history.push(S.overrides);
  updateEditButtons();
}

function updateEditButtons() {
  $('#undoBtn').disabled = !S.history.length;
  $('#clearEditsBtn').disabled = !S.overrides || !S.overrides.some((v) => v >= 0);
}

function afterEdit() {
  S.gl.setOverrides(S.overrides);
  applyOverrides();
  S.gl.setLabels(S.labels);
  updateCounts();
  invalidate();
  render();
  renderLayerList();
  updateEditButtons();
}

function undo() {
  if (!S.history.length) return;
  S.history.undo(S.overrides);
  afterEdit();
}

// ───────────────────────── histogram dragging ─────────────────────────
const hdrag = { idx: -1 };
function histX(e) {
  const r = $('#hist').getBoundingClientRect();
  return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
}

// ───────────────────────── wiring ─────────────────────────
function bindOutputs() {
  const fmt = {
    outline: (v) => (+v ? v + ' px' : 'off'),
    colour: (v) => (+v ? v + ' px' : 'off'),
    despeckle: (v) => (+v ? v + ' px' : 'off'),
    smooth: (v) => v + ' px', snap: (v) => (v > 0 ? v + ' px' : 'off'), count: (v) => v,
    specks: (v) => (v > 0 ? `${v}×${v} px` : 'off'), brushSize: (v) => v + ' px', pickTol: (v) => v,
    bleed: (v) => v + ' px', autoTol: (v) => v, cleanEdge: (v) => (+v ? v + ' px' : 'off'), extend: (v) => (+v ? v + ' px' : 'off'), border: (v) => v + ' px', feather: (v) => v + ' px',
  };
  const outId = { autoTol: 'autoTolOut', cleanEdge: 'cleanEdgeOut', extend: 'extendOut', pickTol: 'pickTolOut', despeckle: 'despeckleOut', colour: 'colourOut', outline: 'outlineOut', count: 'countOut', specks: 'specksOut', smooth: 'smoothOut', snap: 'snapOut', brushSize: 'brushOut', bleed: 'bleedOut', border: 'borderOut', feather: 'featherOut' };
  for (const [id, f] of Object.entries(fmt)) {
    const upd = () => { $('#' + outId[id]).textContent = f($('#' + id).value); };
    $('#' + id).addEventListener('input', upd);
    upd();
  }
}

function init() {
  try {
    S.gl = new GLView($('#view'));
    S.zoom = new Zoom($('#view'), $('#viewport'), () => $('#brushCursor').classList.add('hidden'));
    $('#viewport').addEventListener('zoomgesture', cancelStroke);
    S.zoom.bar.classList.add('hidden');
  } catch (e) {
    $('#drop').innerHTML = `<div><p class="big">WebGL2 isn't available</p><p>${e.message}</p><p class="hint">Try a recent Chrome, Edge, Firefox or Safari.</p></div>`;
    $('#openBtn').disabled = true;
    return;
  }
  bindOutputs();
  bindTouch();
  bindUiMode();
  // phones and low-memory devices: a smaller working size keeps the tab from running out of memory
  const small = Math.min(screen.width, screen.height) < 820 || (navigator.deviceMemory && navigator.deviceMemory <= 4);
  if (small) { $('#procSize').value = '1024'; $('#procSize').dispatchEvent(new Event('input')); }

  // ask on the first visit; if allowed, fetch the depth model now so the first photo is quick
  askModels().then((ok) => {
    if (!ok) return;
    const files = new Map();
    preloadDepth((e) => {
      if (e.status === 'progress' && e.total && !S.source) setStatus('Downloading the depth model… ' + downloadMeter(files, e).text);
    }).then(() => { if (!S.source) setStatus('Depth model ready. Open a photo to start.', 'ok'); });
  });

  // open / drop / paste
  $('#openBtn').onclick = () => $('#fileInput').click();
  $('#fileInput').onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
  $('#openProjectBtn').onclick = () => $('#projectInput').click();
  $('#projectInput').onchange = (e) => { if (e.target.files[0]) openProject(e.target.files[0]); e.target.value = ''; };
  $('#saveBtn').onclick = saveProject;
  $('#floatFixBtn').onclick = floatingToBack;
  $('#pdfBtn').onclick = downloadPdf;
  $('#viewerBtn').onclick = openInViewer;
  $('#cutBtn').onclick = downloadCutFiles;
  $('#ptcBtn').onclick = downloadPrintThenCut;
  $$('[data-example]').forEach((b) => (b.onclick = async () => {
    const name = b.dataset.example;
    busy.show('Loading the example…');
    try {
      const res = await fetch(`samples/${name}.webp`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await openFile(new File([await res.blob()], `${name}.webp`, { type: 'image/webp' }));
    } catch (err) { busy.hide(); setStatus('Could not load the example: ' + err.message, 'warn'); }
  }));
  $('#loadDepthBtn').onclick = () => $('#depthInput').click();
  $('#depthInput').onchange = (e) => { loadDepthMap(e.target.files[0]); e.target.value = ''; };
  $('#redoDepthBtn').onclick = () => runDepth(true);
  let dragDepth = 0;
  addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; document.body.classList.add('dragging'); });
  addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dragging'); } });
  addEventListener('dragover', (e) => e.preventDefault());
  addEventListener('drop', (e) => {
    e.preventDefault(); dragDepth = 0; document.body.classList.remove('dragging');
    const f = [...e.dataTransfer.files].find((f) => f.type.startsWith('image/') || f.name.toLowerCase().endsWith(PROJECT_EXT));
    if (f) openFile(f);
  });
  addEventListener('paste', (e) => {
    const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith('image/'));
    if (item) openFile(item.getAsFile());
  });

  // depth settings (applied on release — these are heavier)
  $('#procSize').onchange = async () => {
    if (!S.source) return;
    busy.show('Resizing…'); await nextFrame();
    setupWorking(); relabel(); busy.hide();
  };
  for (const id of ['smooth', 'snap']) {
    $('#' + id).onchange = async () => {
      if (!S.depth) return;
      busy.show('Processing depth…'); await nextFrame();
      prepareDepth(); relabel(); busy.hide();
    };
  }
  $('#invert').onchange = () => {
    if (!S.depth) return;
    prepareDepth();
    S.cuts = fixCuts(S.cuts.map((c) => 1 - c).reverse());
    relabel();
  };

  // layers
  const setCount = (cuts) => {
    S.n = num('count');
    for (let p = 0; p < (S.overrides?.length ?? 0); p++) if (S.overrides[p] >= S.n) S.overrides[p] = S.n - 1;
    S.active = Math.min(S.active, S.n - 1);
    if (!S.depth) return;
    S.gl.setOverrides(S.overrides);
    if (cuts) S.cuts = cuts.slice(); else autoCuts();
    relabel();
    showSuggestion();
  };
  $('#count').onchange = () => setCount();
  $('#startFrom').onchange = () => {
    const blank = $('#startFrom').value === 'blank';
    $('#depthCuts').classList.toggle('hidden', blank);
    $('#artHint').classList.toggle('hidden', blank);
    $('#hist').classList.toggle('hidden', blank); // depth cuts don't apply when every object is picked by hand
    if (blank) $('#suggest').classList.add('hidden'); else showSuggestion();
    if (blank && S.brushMode !== 'pick') $('#brushMode button[data-mode="pick"]').click();
    if (S.depth) relabel();
    if (!blank) renderHist();
  };
  $('#suggestBtn').onclick = () => {
    if (!S.suggest) return;
    $('#count').value = S.suggest.n;
    $('#count').dispatchEvent(new Event('input'));
    setCount(S.suggest.cuts);
  };
  $('#autoBtn').onclick = () => { autoCuts(); relabel(); };
  $('#specks').onchange = $('#outline').onchange = $('#colour').onchange = $('#despeckle').onchange = $('#autoPick').onchange = $('#lift').onchange = $('#autoTol').onchange = $('#wholeObjects').onchange = () => S.depth && relabel();

  // histogram: drag cut handles, click bands to select layer
  const hist = $('#hist');
  hist.addEventListener('pointerdown', (e) => {
    if (!S.depth) return;
    const x = histX(e), w = hist.getBoundingClientRect().width;
    let best = -1, bd = 10 / w;
    S.cuts.forEach((c, i) => { const d = Math.abs(c - x); if (d < bd) { bd = d; best = i; } });
    if (best >= 0) {
      hdrag.idx = best;
      hist.setPointerCapture(e.pointerId);
      liveCuts = true;
      S.gl.setOverrides(S.overrides);
    } else {
      let L = 0; for (const c of S.cuts) if (x >= c) L++;
      selectLayer(L);
    }
  });
  hist.addEventListener('pointermove', (e) => {
    if (hdrag.idx < 0) {
      const x = histX(e), w = hist.getBoundingClientRect().width;
      hist.style.cursor = S.cuts.some((c) => Math.abs(c - x) < 10 / w) ? 'ew-resize' : 'pointer';
      return;
    }
    const i = hdrag.idx, cuts = S.cuts.slice();
    const lo = (i > 0 ? cuts[i - 1] : 0) + 0.004, hi = (i < cuts.length - 1 ? cuts[i + 1] : 1) - 0.004;
    cuts[i] = Math.min(hi, Math.max(lo, histX(e)));
    S.cuts = cuts;
    renderHist();
    render(); // GPU does the cutting live
  });
  const endDrag = () => {
    if (hdrag.idx < 0) return;
    hdrag.idx = -1;
    liveCuts = false;
    relabel(); // CPU pass: speck cleanup + exact labels for export
  };
  hist.addEventListener('pointerup', endDrag);
  hist.addEventListener('pointercancel', endDrag);
  addEventListener('resize', () => { renderHist(); if (S.view === '3d') schedule3D(); });

  // views
  $$('#viewTabs button').forEach((b) => (b.onclick = () => S.source && setView(b.dataset.view)));
  $('#isolate').onchange = render;

  // brush
  $$('#brushMode button').forEach((b) => (b.onclick = () => {
    S.brushMode = b.dataset.mode;
    $$('#brushMode button').forEach((x) => x.classList.toggle('on', x === b));
    $('#view').classList.toggle('pick', S.brushMode === 'pick');
    $('#pickByWrap').classList.toggle('hidden', S.brushMode !== 'pick');
    $('#pickWrap').classList.toggle('hidden', S.brushMode !== 'pick' || $('#pickBy').value === 'ai');
    $('#brushSizeWrap').classList.toggle('hidden', S.brushMode === 'pick');
  }));
  const view = $('#view');
  view.addEventListener('pointerdown', (e) => {
    if (S.view !== 'layers' || !S.depth || e.button !== 0) return;
    if (S.brushMode === 'pick') { pickDragStart(e); return; }
    view.setPointerCapture(e.pointerId);
    pushUndo();
    brush.down = true; brush.last = null;
    paintTo(e);
  });
  view.addEventListener('pointermove', (e) => { moveCursor(e); if (brush.down) paintTo(e); pickDragMove(e); });
  const endPaint = () => { pickDragEnd(); if (!brush.down) return; brush.down = false; afterEdit(); };
  view.addEventListener('pointerup', endPaint);
  view.addEventListener('pointercancel', endPaint);
  view.addEventListener('pointerleave', () => $('#brushCursor').classList.add('hidden'));
  $('#pickBy').onchange = () => { $('#pickWrap').classList.toggle('hidden', $('#pickBy').value === 'ai'); aiPick.masks = null; };
  $('#undoBtn').onclick = undo;
  $('#clearEditsBtn').onclick = () => { pushUndo(); S.overrides.fill(-1); afterEdit(); };

  addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (touchUI.i >= 0) { touchKey(e); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
    const bs = $('#brushSize');
    if (e.key === '[') { bs.value = Math.max(4, num('brushSize') * 0.8); bs.dispatchEvent(new Event('input')); }
    if (e.key === ']') { bs.value = Math.min(300, num('brushSize') * 1.25); bs.dispatchEvent(new Event('input')); }
    if (/^[1-9]$/.test(e.key) && S.depth) selectLayer(+e.key - 1);
  });

  // export
  const PRESETS = {
    card: { style: 'cumulative', solidBack: true, fillHidden: true, cleanEdge: 10, extend: 0, bleed: 4, border: 0, feather: 0, cutLine: false },
    // each sheet carries only its own pixels, like the Paper Whale sample; clear perspex shows the layers behind
    perspex: { style: 'exact', solidBack: true, fillHidden: true, cleanEdge: 10, extend: 20, bleed: 2, border: 0, feather: 0, cutLine: false },
    // every sheet is the untouched picture from its depth forward: nothing cut out under the
    // layer on top and nothing painted in, so the sheets stack like copies of the original
    original: { style: 'cumulative', solidBack: true, fillHidden: false, cleanEdge: 0, extend: 0, bleed: 0, border: 0, feather: 0, cutLine: false },
  };
  $('#preset').onchange = () => {
    const p = PRESETS[$('#preset').value];
    if (!p) return;
    for (const [id, v] of Object.entries(p)) {
      const el = $('#' + id);
      if (el.type === 'checkbox') el.checked = v; else el.value = v;
      el.dispatchEvent(new Event('input'));
    }
    invalidate();
  };
  for (const id of ['style', 'solidBack', 'fillHidden', 'texture', 'cleanEdge', 'extend', 'bleed', 'border', 'feather', 'cutLine']) {
    $('#' + id).addEventListener('change', () => { $('#preset').value = 'custom'; invalidate(); });
  }
  $('#zipBtn').onclick = downloadZip;
  $('#depthBtn').onclick = async () => downloadBlob(await toPng(depthCanvas()), `${S.name}_depth.png`);

  // 3D
  $('#spacing').addEventListener('input', position3D);
  $('#preview3d').addEventListener('pointermove', (e) => {
    const r = $('#preview3d').getBoundingClientRect();
    rot.y = ((e.clientX - r.left) / r.width - 0.5) * 60;
    rot.x = -((e.clientY - r.top) / r.height - 0.5) * 36;
    position3D();
  });

  renderHist();
}

init();
