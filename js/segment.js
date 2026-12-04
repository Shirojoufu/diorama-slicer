// Click-to-outline with Segment Anything (SlimSAM) via Transformers.js, in the browser.
// The model (~40 MB) is downloaded once and cached; the picture is analysed once per image
// (a few seconds), after which each click takes a fraction of a second. Nothing is uploaded.

import { hasGpu } from './depth.js';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1'; // pinned, as in depth.js
const MODEL = 'Xenova/slimsam-77-uniform';
const REVISION = '5850ab45f587c112167512ffef949107115e26a0';

let lib = null, model = null, processor = null, device = null;
let cache = null; // { key, image, embeddings }

async function load(onProgress) {
  lib ??= await import(TRANSFORMERS_URL);
  if (!model) {
    const progress_callback = (e) => onProgress?.(e);
    processor = await lib.AutoProcessor.from_pretrained(MODEL, { revision: REVISION, progress_callback });
    const tries = (await hasGpu()) ? ['webgpu', 'wasm'] : ['wasm'];
    let lastErr;
    for (const d of tries) {
      try {
        model = await lib.SamModel.from_pretrained(MODEL, { revision: REVISION, device: d, dtype: 'fp32', progress_callback });
        device = d;
        break;
      } catch (e) { lastErr = e; console.warn('SAM load failed on', d, e); }
    }
    if (!model) throw lastErr;
  }
}

/** True once the model has been downloaded and loaded in this page. */
export const segmentLoaded = () => !!model;

/** Forget the analysed picture (call when the working image changes). */
export function resetSegment() { cache = null; }

/**
 * Outlines for the object under (x, y) in working-image pixels.
 * @param {string} key identifies the current image, so it's analysed only once
 * @returns {Promise<{masks: Uint8Array[], device: string}>} largest outline first
 */
export function outlinesAt(rgba, W, H, key, x, y, onProgress) {
  return outlinesFor(rgba, W, H, key, [[x, y]], onProgress);
}

/**
 * Outlines for one object marked by several points (e.g. along a dragged stroke).
 * @returns {Promise<{masks: Uint8Array[], scores: number[], device: string}>} largest first;
 *   scores are the model's own estimate of how good each outline is (0..1)
 */
export async function outlinesFor(rgba, W, H, key, points, onProgress) {
  await load(onProgress);
  if (!cache || cache.key !== key) {
    onProgress?.({ status: 'analysing' });
    const image = new lib.RawImage(new Uint8ClampedArray(rgba), W, H, 4).rgb();
    const inputs = await processor(image);
    cache = { key, image, embeddings: await model.get_image_embeddings(inputs) };
  }
  const inp = await processor(cache.image, { input_points: [[points]] });
  const out = await model({ ...cache.embeddings, input_points: inp.input_points, input_labels: inp.input_labels });
  const [m] = await processor.post_process_masks(out.pred_masks, inp.original_sizes, inp.reshaped_input_sizes);
  const k = m.dims[m.dims.length - 3] ?? 1, N = W * H, data = m.data, iou = out.iou_scores?.data ?? [];
  const masks = [];
  for (let i = 0; i < k; i++) {
    const mask = new Uint8Array(N);
    let area = 0;
    for (let p = 0; p < N; p++) if (data[i * N + p]) { mask[p] = 1; area++; }
    if (area) masks.push({ mask, area, score: iou[i] ?? 0 });
  }
  masks.sort((a, b) => b.area - a.area);
  return { masks: masks.map((m) => m.mask), scores: masks.map((m) => m.score), device };
}
