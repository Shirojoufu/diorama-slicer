# Diorama Slicer

Splits a photo into depth layers for a diorama / shadow-box effect. It runs entirely in the browser as a static site, so it works on GitHub Pages.

**Try it:** https://shirojoufu.github.io/diorama-slicer/ · [How to use](https://shirojoufu.github.io/diorama-slicer/guide.html) — the layers it exports drop straight into [Diorama Viewer](https://github.com/Shirojoufu/diorama-viewer).

## How it works

1. **Depth estimation.** [Depth Anything V2](https://huggingface.co/onnx-community/depth-anything-v2-small) runs in the browser through [Transformers.js](https://huggingface.co/docs/transformers.js), using WebGPU when it's available and WASM otherwise. The model is downloaded once and then cached, and only after the visitor agrees to the download (27 MB, or 99 MB on the GPU). Photos never leave your computer. The library and model versions are pinned, so visitors always get the exact code that was tested.
2. **Depth clean-up.** Smoothing, followed by a guided filter that snaps depth edges to the photo's real outlines.
3. **Cutting into layers.** The app suggests how many layers the picture really has: it merges neighbouring depth slices that hold the same colours with no clear depth gap between them (a black sky whose depth drifts slightly counts as one layer), and offers a one-click **Use N layers**. The depth range is split at *N−1* cut points. They're placed automatically by exact 1-D k-means (dynamic programming, so it never gets stuck on a poor split), and you can drag them on the histogram. A **WebGL2 fragment shader** does the per-pixel cutting and overlay, so dragging a cut point updates the view instantly.
4. **Cleaning up the cut.** These run automatically after each cut:
   - **Snap cuts to colours:** thin slivers left along a cut, such as a halo of sky around an object, move to the neighbouring layer whose average colour they match.
   - **Keep floating objects whole:** a second scan finds large objects that the first cut split across several layers and that don't touch the bottom edge, such as a whale in the sky, and moves each one onto a single layer. Ground that touches the bottom edge keeps its receding strips.
   - **Auto-pick objects:** every object-sized region of even colour is kept whole on one layer, and objects sitting on the back layer (clouds, a moon) are lifted onto their own sheet.
   - **Despeckle:** a Gaussian vote removes specks and ragged fringes.
   - **Smooth outlines:** rounds off pixel-stepped edges into clean shapes that are easy to cut.
5. **Fixing mistakes by hand.**
   - **Pick object:** click once and the whole object, grown out by colour with its holes filled, moves onto the selected layer. **Shift+click** takes every object of that colour (all the clouds at once), and **dragging** takes every object the stroke crosses. Pick by **AI outline** uses [Segment Anything (SlimSAM)](https://huggingface.co/Xenova/slimsam-77-uniform) instead, which finds shaded or patterned objects by shape; click the same spot again for a smaller or larger outline.
   - **Start from a blank background:** for a layout that doesn't follow real depth, everything starts on the back layer and you pick each object onto the sheet you want.
   - **Paint layer:** a brush for anything else.
   - **Touch up a sheet:** in the Each layer view, any single sheet can be cleaned afterwards. **Heal** paints over leftover marks with the surrounding scenery, **Erase** makes an area transparent, and **Restore** undoes either.
   - All of it can be undone.
6. **Export.** Every layer is a full-size transparent PNG, so they all line up. The **Made for** preset picks sensible settings:
   - **Clear perspex sheets (Diorama Viewer)**, the default: each sheet carries only its own pixels, on top of a full back layer.
   - **Card or foam board stack:** each layer includes everything in front of it, so there are no holes to cut out.
   - **Original picture on every layer:** each sheet is the untouched picture from its depth forward, with no cut-outs and nothing painted in.

   Other options: hidden areas filled with the surrounding scenery (push-pull inpainting, with the picture's own texture copied in and light outlines around objects cleaned away), layers extended a little way behind the objects in front of them so no gap shows from an angle, bleed/overlap, a white cutting border, a soft edge and a cut line. You get a ZIP whose `layers/` folder holds `01-back.png` … `NN-front.png` (named after your sheets if you name them), plus the depth map and build instructions.
7. **Taking it further.**
   - **Open in Diorama Viewer** sends the sheets straight into [Diorama Viewer](https://github.com/Shirojoufu/diorama-viewer) in a new tab, no ZIP needed.
   - **Print Then Cut images (Cricut / Silhouette):** one PNG per sheet sized for the 6.75 × 9.25 in Print Then Cut area at 300 dpi, each with a thin frame so every sheet is the same size; the machine prints its own registration marks and cuts.
   - **Printable PDF:** one page per sheet at a real size (A5 to A3, Letter, 5×7 or 8×10 in), all at the same scale, with corner marks, for cutting by hand.
   - **Cut lines (SVG):** the outline of every sheet in millimetres, lining up with the PDF, for laser cutters that can align to the print.
   - **Loose pieces warning:** for card builds, pieces that don't reach the picture's edge (and would come loose once cut) are flagged, with a one-click fix.
   - **Save project:** one `.diorama` file holds the picture, depth, every pick and touch-up, sheet names and settings; open it later to carry on.

The app has a **Simple** mode (the essentials) and an **Advanced** mode (every setting), zoom and pan (scroll wheel, middle- or Space-drag, pinch), a phone and tablet layout, and a **Try an example** button.

## Run locally

ES modules don't load from `file://`, so serve the folder:

```sh
python -m http.server 8000
# then open http://localhost:8000
```

## Deploy to GitHub Pages

1. Push this repo to GitHub.
2. Go to **Settings → Pages → Build and deployment** and set *Source: GitHub Actions*. The workflow in `.github/workflows/pages.yml` then checks the scripts and publishes the site on every push to `main`.
3. The site is published at `https://<user>.github.io/<repo>/`.

`.nojekyll` is included so Pages serves the files as they are.

## Views

**Layers** (coloured overlay to edit on), **Original**, **Depth**, **Each layer** (every sheet on its own, exactly as it will export) and **3D preview**.

## Browser support

You need WebGL2, which every current browser has. WebGPU makes depth estimation much faster (Chrome/Edge). Without it, the model runs on the CPU, which takes a few seconds.

## Files

| File | Purpose |
|---|---|
| `index.html`, `style.css` | UI |
| `guide.html` | Illustrated user guide |
| `js/app.js` | App state, UI wiring, layer export, 3D preview |
| `js/gl.js` | WebGL2 renderer (layer cutting/overlay shader) |
| `js/depth.js` | Depth model loading and inference |
| `js/segment.js` | Segment Anything outlines for AI picking |
| `js/consent.js` | Asks before any model is downloaded |
| `js/imageops.js` | Blur, guided filter, k-means cuts, layer-count suggestion, cleanup, object picking, distance transform, push-pull fill, texture transfer |
| `js/zip.js` | Minimal ZIP writer and reader |
| `js/print.js` | Page layout, outline tracing for SVG cut files, minimal PDF writer |
| `js/zoom.js` | Zoom and pan |
| `js/ai-lib.js` | Loads Transformers.js and the models from this site |
| `vendor/transformers-3.8.1/` | Transformers.js 3.8.1 (from npm) and its WebAssembly runtime |
| `vendor/goatcounter/` | GoatCounter's visit counter |
| `models/` | Depth Anything V2 Small (8-bit) and SlimSAM, verified copies of the Hugging Face files |
| `samples/` | The Paper Whale example |

## Visit counts

The published site counts visits with [GoatCounter](https://www.goatcounter.com), which doesn't use cookies. Its script is vendored in [vendor/goatcounter/](vendor/goatcounter/count.js) (`count.v5.js`, unmodified, ISC licence), so no outside code runs on the page. It records the page, the referring page, the browser, the screen size and an approximate location, and never anything about your images. Copies opened from disk or a local server aren't counted. If you host your own copy, remove the script tag or put in your own GoatCounter address.

## Licence

[MIT](LICENSE). The AI models it downloads are separate works, both under Apache-2.0: [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) and [SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform), run with [Transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0).
