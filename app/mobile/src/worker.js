// Background worker: runs separation, effects and encoding off the UI thread.
// Neural separation runs either natively (Android plugin, requested from the main thread) or with
// onnxruntime-web (wasm) inside this worker as a fallback.
import * as ort from "onnxruntime-web/wasm";
import { MDX_MODELS, mdxSeparate, sessionRunner } from "./mdx.js";
import * as pipeline from "./pipeline.js";

const cancelled = new Set();
const pendingNative = new Map();
let wasmSession = null;
let nativeReq = 0;

async function wasmRunner(env) {
  const cfg = MDX_MODELS["mdx-kim2"];
  if (!wasmSession) {
    ort.env.wasm.wasmPaths = env.wasmPaths;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const bytes = env.modelBytes || new Uint8Array(await (await fetch(env.modelUrl)).arrayBuffer());
    wasmSession = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
  return sessionRunner(ort, wasmSession, cfg);
}

function makeCtx(id, env) {
  const isCancelled = () => cancelled.has(id);
  const progress = (frac, msg) => postMessage({ type: "progress", id, frac, msg });
  const cfg = MDX_MODELS["mdx-kim2"];
  const mdx = async (channels, opts) => {
    if (env.mdx === "native") {
      const req = ++nativeReq;
      const copies = channels.map((c) => Float32Array.from(c));
      const vocals = await new Promise((resolve, reject) => {
        pendingNative.set(req, { resolve, reject, onProgress: opts.onProgress });
        postMessage({ type: "native-mdx", id, req, channels: copies, overlap: opts.overlap, cfg }, copies.map((c) => c.buffer));
      });
      const n = channels[0].length;
      const voc = channels.map((_, ci) => vocals[Math.min(ci, vocals.length - 1)]);
      const inst = channels.map((c, ci) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = c[i] - voc[ci][i] * cfg.compensate; return o; });
      return { vocals: voc, instrumental: inst };
    }
    return mdxSeparate(channels, await wasmRunner(env), cfg, { ...opts, isCancelled });
  };
  return { available: new Set(env.available), mdx, progress, isCancelled };
}

const transferables = (files) => files.map((f) => f.bytes.buffer);

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "cancel") { cancelled.add(m.id); return; }
  if (m.type === "native-progress") { pendingNative.get(m.req)?.onProgress?.(m.frac, m.msg); return; }
  if (m.type === "native-result") {
    const p = pendingNative.get(m.req);
    pendingNative.delete(m.req);
    if (p) (m.error ? p.reject(new Error(m.error)) : p.resolve(m.vocals));
    return;
  }
  const ctx = makeCtx(m.id, m.env);
  try {
    if (m.type === "job") {
      const { result, files } = await pipeline.run(m.audio, m.settings, ctx, m.index);
      postMessage({ type: "done", id: m.id, result, files }, transferables(files));
    } else if (m.type === "preview") {
      const r = await pipeline.preview(m.audio, m.settings, m.start, m.end, ctx);
      postMessage({ type: "done", id: m.id, result: r }, Object.values(r.files).map((b) => b.buffer));
    }
  } catch (err) {
    const msg = String(err && err.message || err);
    postMessage({ type: msg === "cancelled" ? "cancelled" : "error", id: m.id, error: msg });
  } finally {
    cancelled.delete(m.id);
  }
};
