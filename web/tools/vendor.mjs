// Copy the onnxruntime-web runtime (WebGPU + WASM build) into web/vendor/.
import { copyFileSync, mkdirSync } from "node:fs";
const src = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const dst = new URL("../vendor/", import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ["ort.min.mjs", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]) copyFileSync(new URL(f, src), new URL(f, dst));
console.log("vendored onnxruntime-web");
