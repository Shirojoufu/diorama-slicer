// Loads Transformers.js and the AI models from this site (vendor/ and models/), so the app
// doesn't depend on any other server. Files are exact copies of the published versions:
// Transformers.js 3.8.1 from npm, model files checked against Hugging Face's SHA-256 sums.
// Hugging Face stays as a fallback for anything not kept here (the 99 MB GPU depth model).

const VENDOR = new URL('../vendor/transformers-3.8.1/', import.meta.url).href;
let lib = null;

export async function loadTransformers() {
  if (lib) return lib;
  lib = await import(VENDOR + 'transformers.min.js');
  lib.env.localModelPath = new URL('../models/', import.meta.url).href;
  lib.env.allowLocalModels = true;   // look here first…
  lib.env.allowRemoteModels = true;  // …then Hugging Face, for files not hosted here
  lib.env.backends.onnx.wasm.wasmPaths = VENDOR; // the WebAssembly engine, also served from here
  return lib;
}
