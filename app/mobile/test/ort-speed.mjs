// Time one MDX chunk with onnxruntime-web (wasm) at a given thread count: node test/ort-speed.mjs <model> <threads>
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";

const [model, threads = "1"] = process.argv.slice(2);
ort.env.wasm.numThreads = Number(threads);
const s = await ort.InferenceSession.create(readFileSync(model), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
const x = new Float32Array(4 * 3072 * 256).map(() => (Math.random() - 0.5) * 0.2);
const feed = { [s.inputNames[0]]: new ort.Tensor("float32", x, [1, 4, 3072, 256]) };
await s.run(feed);
const t = Date.now();
await s.run(feed);
console.log(`onnxruntime-web wasm, ${threads} thread(s): ${Date.now() - t} ms per chunk`);
