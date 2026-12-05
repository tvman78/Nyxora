// Parity check: the on-device MDX engine against the numpy reference (which matches audio-separator).
// Usage: node test/mdx-parity.mjs <model.onnx> <ref_x.f32> <ref_v.f32>   (interleaved stereo float32)
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { MDX_MODELS, mdxSeparate, sessionRunner } from "../src/mdx.js";

const [modelPath, xPath, vPath] = process.argv.slice(2);
const toChannels = (buf) => {
  const f = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const n = f.length / 2, L = new Float32Array(n), R = new Float32Array(n);
  for (let i = 0; i < n; i++) { L[i] = f[2 * i]; R[i] = f[2 * i + 1]; }
  return [L, R];
};
const x = toChannels(readFileSync(xPath)), ref = toChannels(readFileSync(vPath));
const cfg = MDX_MODELS["mdx-kim2"];

ort.env.wasm.numThreads = 1; // phones run single-threaded without cross-origin isolation
let t0 = Date.now();
const session = await ort.InferenceSession.create(readFileSync(modelPath), { executionProviders: ["wasm"] });
console.log(`session ${Date.now() - t0} ms`);
const runModel = sessionRunner(ort, session, cfg);
let modelMs = 0;
const timedRun = async (input) => { const t = Date.now(); const r = await runModel(input); modelMs += Date.now() - t; return r; };
t0 = Date.now();
const out = await mdxSeparate(x, timedRun, cfg, { overlap: 0.25, onProgress: (f, m) => process.stdout.write(`\r${m}   `) });
const total = Date.now() - t0;
console.log(`\nseparated ${(x[0].length / 44100).toFixed(1)} s in ${total} ms (model ${modelMs} ms, dsp ${total - modelMs} ms)`);

let dot = 0, ee = 0, rr = 0, err = 0;
for (let c = 0; c < 2; c++) for (let i = 0; i < ref[c].length; i++) {
  const a = out.vocals[c][i], b = ref[c][i];
  dot += a * b; ee += a * a; rr += b * b; err += (a - b) ** 2;
}
const corr = dot / Math.sqrt(ee * rr), ratio = Math.sqrt(ee / rr), errDb = 10 * Math.log10(err / rr);
console.log(`vocals vs reference: correlation ${corr.toFixed(6)}, level ratio ${ratio.toFixed(5)}, error ${errDb.toFixed(1)} dB`);
if (!(corr > 0.999 && Math.abs(ratio - 1) < 0.01)) { console.log("PARITY FAILED"); process.exit(1); }
console.log("PARITY OK");
