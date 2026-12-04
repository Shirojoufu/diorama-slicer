// Monocular depth estimation in the browser with Depth Anything V2 (via Transformers.js).
// The model (~25–100 MB) is downloaded once from the Hugging Face hub and cached by the browser.
// Images are processed locally; nothing is uploaded.

// Exact versions are pinned so the code and weights that run are the ones this app was tested
// with; a later change upstream can't alter (or break) what visitors download.
const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const MODEL = 'onnx-community/depth-anything-v2-small';
const REVISION = '4472b7362082ad9968fee890ca0f1e5aca36b93d';
const MODEL_INPUT_MAX = 1024; // the model itself works at ~518 px; no need to send more

let lib = null;
let current = null;          // { pipe, label }
let loading = null;          // promise while the model is being downloaded ahead of time
let progressSink = null;

// Only offer WebGPU when the browser can actually hand out an adapter. A failed WebGPU
// start-up leaves the ONNX runtime unable to fall back to WASM in the same page, so it
// must not be attempted on machines without a usable GPU.
let gpuOk = null;
export async function hasGpu() {
  if (gpuOk === null) {
    try { gpuOk = !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { gpuOk = false; }
  }
  return gpuOk;
}

async function attempts() {
  const list = [];
  if (await hasGpu()) list.push({ device: 'webgpu', dtype: 'fp32', label: 'GPU (WebGPU)' });
  list.push({ device: 'wasm', dtype: 'q8', label: 'CPU (WASM, 8-bit)' });
  list.push({ device: 'wasm', dtype: 'fp32', label: 'CPU (WASM)' });
  return list;
}

async function loadPipe(a) {
  lib ??= await import(TRANSFORMERS_URL);
  const pipe = await lib.pipeline('depth-estimation', MODEL, {
    revision: REVISION,
    device: a.device,
    dtype: a.dtype,
    progress_callback: (e) => progressSink?.(e),
  });
  return { pipe, label: a.label };
}

/** Download the model ahead of time (after the visitor agrees), so the first photo is quick. */
export function preloadDepth(onProgress) {
  if (current || loading) return loading ?? Promise.resolve();
  progressSink = onProgress;
  loading = (async () => {
    for (const a of await attempts()) {
      try { current = await loadPipe(a); return; } catch (err) { console.warn('Depth preload failed', a.label, err); }
    }
  })().finally(() => { loading = null; });
  return loading;
}

function toBlobURL(canvas) {
  const s = Math.min(1, MODEL_INPUT_MAX / Math.max(canvas.width, canvas.height));
  const c = document.createElement('canvas');
  c.width = Math.round(canvas.width * s);
  c.height = Math.round(canvas.height * s);
  c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(URL.createObjectURL(b)), 'image/png'));
}

/**
 * Estimate depth for a canvas.
 * @returns {Promise<{data: Float32Array, w: number, h: number, label: string}>}
 *          data normalised to 0..1 where 1 = nearest to the camera.
 */
export async function estimateDepth(canvas, onProgress) {
  progressSink = onProgress;
  if (loading) await loading; // a preload is under way: let it finish, reporting progress here
  progressSink = onProgress;
  const url = await toBlobURL(canvas);
  try {
    let lastErr;
    const list = current ? [null, ...(await attempts())] : await attempts();
    for (const a of list) {
      try {
        if (a) current = await loadPipe(a);
        onProgress?.({ status: 'running', label: current.label });
        const out = await current.pipe(url);
        return { ...readOutput(out), label: current.label };
      } catch (err) {
        console.warn('Depth attempt failed', a ?? current?.label, err);
        lastErr = err;
        current = null;
      }
    }
    throw lastErr ?? new Error('Depth estimation failed');
  } finally {
    URL.revokeObjectURL(url);
    progressSink = null;
  }
}

function readOutput(out) {
  if (Array.isArray(out)) out = out[0];
  let data, w, h;
  const t = out.predicted_depth;
  if (t && t.dims && t.data) {
    h = t.dims[t.dims.length - 2];
    w = t.dims[t.dims.length - 1];
    data = Float32Array.from(t.data);
  } else {
    const img = out.depth;
    w = img.width; h = img.height;
    data = new Float32Array(w * h);
    const ch = img.channels ?? img.data.length / (w * h);
    for (let i = 0; i < w * h; i++) data[i] = img.data[i * ch];
  }
  let lo = Infinity, hi = -Infinity;
  for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const span = hi - lo || 1;
  for (let i = 0; i < data.length; i++) data[i] = (data[i] - lo) / span;
  return { data, w, h };
}
