// On-device stand-in for the desktop engine's HTTP API. app.js calls window.NyxLocal.request(path, opts)
// instead of fetch, and NyxLocal.subscribe(fn) instead of the WebSocket, so the UI is identical on phones.
// Heavy work runs in a Web Worker; decoding uses WebAudio at the file's own sample rate (no resampling).
import { Capacitor, registerPlugin } from "@capacitor/core";
import { Directory, Encoding, Filesystem } from "@capacitor/filesystem";
import { Share } from "@capacitor/share";
import { encodeWav, sniff } from "./codecs.js";
import { MDX_MODELS } from "./mdx.js";
import * as P from "./pipeline.js";
import * as Ed from "./editor.js";

// Older Android System WebViews (before Chrome 98) have no structuredClone; all settings here are plain JSON.
if (typeof globalThis.structuredClone !== "function") globalThis.structuredClone = (o) => JSON.parse(JSON.stringify(o));
const VERSION = __NYX_VERSION__; // replaced at build time
const native = Capacitor.isNativePlatform();
// The native engine plugin (Android; iOS once its onnxruntime package can be built). Without it, phones run the
// model with onnxruntime-web inside the worker (slower, same results).
const Engine = native && Capacitor.isPluginAvailable("NyxEngine") ? registerPlugin("NyxEngine") : null;
const MODEL_PATH = "models/" + MDX_MODELS["mdx-kim2"].file; // app data folder, when there is no native engine
const MODEL = MDX_MODELS["mdx-kim2"];
const OUT_DIR = "Nyxora";

// ------------------------------------------------------------------ logs (= /api/logs)
const logLines = [];
function log(level, msg) {
  const ts = new Date().toISOString().replace("T", " ").slice(0, 19);
  logLines.push(`${ts} ${level.padEnd(7)} mobile: ${msg}`);
  if (logLines.length > 2000) logLines.shift();
}
addEventListener("error", (e) => log("ERROR", `${e.message} @ ${e.filename}:${e.lineno}`));
addEventListener("unhandledrejection", (e) => log("ERROR", `unhandled: ${e.reason && e.reason.message || e.reason}`));

// ------------------------------------------------------------------ worker
const worker = new Worker("local/worker.js", { type: "module" });
const waiting = new Map(); // id -> {resolve, reject, onProgress}
let nextId = 1;
worker.onmessage = async (e) => {
  const m = e.data;
  const w = waiting.get(m.id);
  if (m.type === "progress") return w?.onProgress?.(m.frac, m.msg);
  if (m.type === "native-mdx") return runNativeMdx(m);
  if (!w) return;
  waiting.delete(m.id);
  if (m.type === "done") w.resolve(m);
  else if (m.type === "cancelled") w.reject(Object.assign(new Error("cancelled"), { cancelled: true }));
  else w.reject(new Error(m.error));
};
function call(msg, onProgress, transfer = []) {
  const id = nextId++;
  return { id, promise: new Promise((resolve, reject) => { waiting.set(id, { resolve, reject, onProgress }); worker.postMessage({ ...msg, id }, transfer); }) };
}

// ------------------------------------------------------------------ native model runner (Android plugin)
async function cacheDirUri() { return (await Filesystem.getUri({ path: "", directory: Directory.Cache })).uri; }
async function writeBinary(path, bytes, directory) {
  const CH = 3 * 1024 * 1024; // multiple of 3: chunk boundaries stay base64-aligned
  for (let o = 0; o < bytes.length || o === 0; o += CH) {
    const part = bytes.subarray(o, Math.min(o + CH, bytes.length));
    let s = "";
    for (let i = 0; i < part.length; i += 0x8000) s += String.fromCharCode.apply(null, part.subarray(i, i + 0x8000));
    const data = btoa(s);
    if (o === 0) await Filesystem.writeFile({ path, data, directory, recursive: true });
    else await Filesystem.appendFile({ path, data, directory });
    if (!bytes.length) break;
  }
}
let nativeProgressHandle = null;
async function runNativeMdx(m) {
  const tag = `mdx-${m.req}`;
  try {
    const n = m.channels[0].length, nc = m.channels.length;
    const inter = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) { inter[2 * i] = m.channels[0][i]; inter[2 * i + 1] = m.channels[Math.min(1, nc - 1)][i]; }
    await writeBinary(`${tag}-in.f32`, new Uint8Array(inter.buffer), Directory.Cache);
    const dir = await cacheDirUri();
    nativeProgressHandle?.remove?.();
    nativeProgressHandle = await Engine.addListener("mdxProgress", (p) => worker.postMessage({ type: "native-progress", req: m.req, frac: p.fraction, msg: p.message }));
    const res = await Engine.separate({ input: `${dir}/${tag}-in.f32`, output: `${dir}/${tag}-out.f32`, frames: n, overlap: m.overlap, model: MODEL.file, nFft: m.cfg.nFft, hop: m.cfg.hop, dimF: m.cfg.dimF, dimT: m.cfg.dimT });
    const buf = await (await fetch(Capacitor.convertFileSrc(res.output))).arrayBuffer();
    const f = new Float32Array(buf), L = new Float32Array(n), R = new Float32Array(n);
    for (let i = 0; i < n; i++) { L[i] = f[2 * i]; R[i] = f[2 * i + 1]; }
    const vocals = nc === 1 ? [L.map((v, i) => (v + R[i]) / 2)] : [L, R];
    worker.postMessage({ type: "native-result", req: m.req, vocals }, vocals.map((v) => v.buffer));
    log("INFO", `native separation: ${(n / 1).toLocaleString()} frames, ${res.seconds?.toFixed?.(1)} s on ${res.device || "cpu"}`);
  } catch (err) {
    worker.postMessage({ type: "native-result", req: m.req, error: String(err && err.message || err) });
  } finally {
    Filesystem.deleteFile({ path: `${tag}-in.f32`, directory: Directory.Cache }).catch(() => {});
    Filesystem.deleteFile({ path: `${tag}-out.f32`, directory: Directory.Cache }).catch(() => {});
  }
}

// ------------------------------------------------------------------ model ("Quality Pack" on phones)
const qp = { state: "idle", step: "", percent: 0, detail: "", error: null };
let modelReady = false;
async function refreshModel() {
  if (Engine) {
    try { modelReady = (await Engine.modelStatus({ file: MODEL.file, bytes: MODEL.bytes })).installed; } catch { modelReady = false; }
  } else if (native) {
    try { modelReady = (await Filesystem.stat({ path: MODEL_PATH, directory: Directory.Data })).size === MODEL.bytes; } catch { modelReady = false; }
  } else {
    try { modelReady = (await fetch(localModelUrl(), { method: "HEAD" })).ok; } catch { modelReady = false; }
  }
  return modelReady;
}
const localModelUrl = () => new URL(`models/${MODEL.file}`, location.href).href; // browser/dev builds only
async function installModelWithoutEngine() {
  const part = `${MODEL_PATH}.part`;
  const h = await Filesystem.addListener("progress", (p) => {
    qp.percent = Math.min(100, Math.floor((p.bytes * 100) / MODEL.bytes));
    qp.detail = `${MODEL.file} · ${(p.bytes / 1e6).toFixed(0)} / ${(MODEL.bytes / 1e6).toFixed(0)} MB`;
  });
  try {
    await Filesystem.downloadFile({ url: MODEL.url, path: part, directory: Directory.Data, recursive: true, progress: true });
    const size = (await Filesystem.stat({ path: part, directory: Directory.Data })).size;
    if (size !== MODEL.bytes) throw new Error(`download incomplete (${size} of ${MODEL.bytes} bytes)`);
    await Filesystem.deleteFile({ path: MODEL_PATH, directory: Directory.Data }).catch(() => {});
    await Filesystem.rename({ from: part, to: MODEL_PATH, directory: Directory.Data, toDirectory: Directory.Data });
  } finally { h.remove(); }
}
async function installModel() {
  if (!native) { qp.state = "failed"; qp.error = "Downloading models needs the Android or iOS app"; return; }
  Object.assign(qp, { state: "running", step: "Separation models", percent: 0, detail: MODEL.file, error: null });
  if (!Engine) {
    try {
      await installModelWithoutEngine();
      await refreshModel();
      Object.assign(qp, { state: modelReady ? "done" : "failed", percent: 100, error: modelReady ? null : "download incomplete" });
      log("INFO", `model installed: ${MODEL.file}`);
    } catch (err) {
      Object.assign(qp, { state: "failed", error: String(err.message || err) });
      log("ERROR", `model download failed: ${err.message || err}`);
    }
    return;
  }
  const h = await Engine.addListener("modelProgress", (p) => { qp.percent = p.percent; qp.detail = `${MODEL.file} · ${(p.received / 1e6).toFixed(0)} / ${(MODEL.bytes / 1e6).toFixed(0)} MB`; });
  try {
    await Engine.downloadModel({ url: MODEL.url, file: MODEL.file, bytes: MODEL.bytes });
    await refreshModel();
    Object.assign(qp, { state: modelReady ? "done" : "failed", percent: 100, error: modelReady ? null : "download incomplete" });
    log("INFO", `model installed: ${MODEL.file}`);
  } catch (err) {
    Object.assign(qp, { state: String(err.message).includes("cancel") ? "cancelled" : "failed", error: String(err.message || err) });
    log("ERROR", `model download failed: ${err.message || err}`);
  } finally { h.remove(); }
}
const qpStatus = () => ({ ...qp, installed: modelReady, target: native ? "on-device" : "browser", location: native ? "App storage" : "models/", scope: "mobile" });

// ------------------------------------------------------------------ decoding
const files = new Map(); // id -> {file, meta}
let fileSeq = 0;
async function decode(file) {
  const buf = await file.arrayBuffer();
  const head = sniff(new Uint8Array(buf, 0, Math.min(buf.byteLength, 1 << 20)));
  const sr = head.sr || 48000;
  const ctx = new OfflineAudioContext(1, 1, sr);
  const ab = await ctx.decodeAudioData(buf);
  const channels = [];
  for (let c = 0; c < Math.min(ab.numberOfChannels, 2); c++) channels.push(ab.getChannelData(c).slice());
  return { channels, sr: ab.sampleRate, subtype: head.subtype || "PCM_24", format: head.format, name: file.name };
}

// ------------------------------------------------------------------ outputs
const outputs = new Map(); // display path -> uri/blob url
async function saveOutput(name, bytes) {
  if (!native) {
    const url = URL.createObjectURL(new Blob([bytes], { type: name.endsWith(".flac") ? "audio/flac" : "audio/wav" }));
    const path = `${OUT_DIR}/${name}`;
    outputs.set(path, url);
    const a = document.createElement("a"); a.href = url; a.download = name; a.click();
    return path;
  }
  for (const directory of [Directory.Documents, Directory.External]) {
    try {
      const dot = name.lastIndexOf("."), stem = name.slice(0, dot), ext = name.slice(dot);
      let candidate = name;
      for (let i = 2; ; i++) {
        try { await Filesystem.stat({ path: `${OUT_DIR}/${candidate}`, directory }); candidate = `${stem} (${i})${ext}`; } catch { break; }
      }
      await writeBinary(`${OUT_DIR}/${candidate}`, bytes, directory);
      const uri = (await Filesystem.getUri({ path: `${OUT_DIR}/${candidate}`, directory })).uri;
      const shown = `${directory === Directory.Documents ? "Documents" : "Android/data"}/${OUT_DIR}/${candidate}`;
      outputs.set(shown, uri);
      return shown;
    } catch (err) { log("WARNING", `could not write to ${directory}: ${err.message || err}`); }
  }
  throw new Error("could not save the output file");
}

// ------------------------------------------------------------------ queue (= jobs.JobQueue)
const jobs = [];
const listeners = new Set();
let paused = false, running = null, jobIndex = 0;
const toDict = (j) => ({ id: j.id, source: j.source, name: j.name, state: j.state, progress: Math.round(j.progress * 1e4) / 1e4, message: j.message, eta: j.eta, elapsed: j.started ? ((j.finished || Date.now()) - j.started) / 1000 : 0, settings: j.settings, result: j.result, error: j.error });
function emit(type, job) {
  const ev = { type, paused };
  if (type === "list") ev.jobs = jobs.map(toDict);
  if (job) ev.job = toDict(job);
  for (const fn of listeners) { try { fn(ev); } catch (err) { log("DEBUG", `listener: ${err}`); } }
}
function eta(job) { // smoothed remaining time from progress
  const now = Date.now(), el = (now - job.started) / 1000;
  if (job.progress <= 0.01 || el <= 0) return null;
  return Math.max(0, (el / job.progress) * (1 - job.progress));
}
async function pump() {
  if (running || paused) return;
  const job = jobs.find((j) => j.state === "queued");
  if (!job) return;
  running = job; job.state = "running"; job.started = Date.now(); jobIndex++;
  emit("updated", job);
  let last = 0;
  const progress = (frac, msg) => {
    job.progress = Math.max(job.progress, Math.min(frac, 1)); job.message = msg || job.message; job.eta = eta(job);
    if (Date.now() - last > 250 || frac >= 1) { last = Date.now(); emit("updated", job); }
  };
  try {
    progress(0, "loading");
    const entry = files.get(job.source);
    const audio = await decode(entry.file);
    const env = await workerEnv();
    const c = call({ type: "job", audio, settings: job.settings, index: jobIndex, env }, progress, [...audio.channels.map((x) => x.buffer), ...envTransfer(env)]);
    job.worker = c.id;
    const done = await c.promise;
    for (let i = 0; i < done.files.length; i++) {
      const f = done.files[i];
      const out = done.result.outputs.find((o) => o.stem === f.stem && !o.skipped && !o.path);
      if (out) out.path = await saveOutput(f.name, new Uint8Array(f.bytes.buffer || f.bytes));
    }
    job.result = done.result;
    Object.assign(job, { state: "done", progress: 1, message: "done", eta: 0 });
    log("INFO", `job done: ${job.name} -> ${done.files.length} file(s) in ${done.result.seconds.toFixed(1)}s (${done.result.model})`);
  } catch (err) {
    if (err.cancelled || job.cancelRequested) Object.assign(job, { state: "cancelled", message: "cancelled" });
    else { Object.assign(job, { state: "failed", message: "failed", error: `${err.name || "Error"}: ${err.message}` }); log("ERROR", `job failed: ${job.name}: ${err.stack || err}`); }
  } finally {
    job.finished = Date.now(); running = null; emit("updated", job);
    setTimeout(pump, 0);
  }
}
let workerHasModel = false;
async function workerEnv() {
  await refreshModel();
  const wasm = modelReady && !Engine;
  const env = {
    available: ["builtin", "builtin-speech", ...(modelReady ? ["mdx-kim2"] : [])],
    mdx: modelReady ? (Engine ? "native" : "wasm") : null,
    modelUrl: !wasm ? null : native ? Capacitor.convertFileSrc((await Filesystem.getUri({ path: MODEL_PATH, directory: Directory.Data })).uri) : localModelUrl(),
    wasmPaths: new URL("local/", location.href).href,
  };
  // Hand the model to the worker once, read on this thread (app file URLs are not guaranteed inside workers).
  if (wasm && native && !workerHasModel) {
    env.modelBytes = new Uint8Array(await (await fetch(env.modelUrl)).arrayBuffer());
    workerHasModel = true;
  }
  return env;
}
const envTransfer = (env) => (env.modelBytes ? [env.modelBytes.buffer] : []);

// ------------------------------------------------------------------ previews
const previews = [];
async function makePreview(body) {
  const entry = files.get(body.source);
  if (!entry) throw new Error(`file not found: ${body.source}`);
  const settings = P.resolveSettings(body);
  const start = Number(body.start || 0);
  let end = Number(body.end ?? start + 20);
  if (end - start > 120) end = start + 120;
  const audio = await decode(entry.file);
  // only send the requested segment to the worker
  const a = Math.max(0, Math.floor(start * audio.sr) - 1), b = Math.min(audio.channels[0].length, Math.ceil(end * audio.sr) + 1);
  const seg = { ...audio, channels: audio.channels.map((c) => c.slice(a, b)) };
  const off = a / audio.sr;
  const env = await workerEnv();
  const c = call({ type: "preview", audio: seg, settings, start: start - off, end: end - off, env }, null, [...seg.channels.map((x) => x.buffer), ...envTransfer(env)]);
  const { result } = await c.promise;
  while (previews.length >= 4) previews.shift().forEach((u) => URL.revokeObjectURL(u));
  const urls = {};
  for (const [k, bytes] of Object.entries(result.files)) urls[k] = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
  previews.push(Object.values(urls));
  return { start: result.start + off, end: result.end + off, model: result.model, notes: result.notes, checks: result.checks, urls };
}

// ------------------------------------------------------------------ editor (= editor.py)
// Sources are added files ("file:N/name") or finished outputs (display path -> saved file uri).
const decoded = new Map(); // source -> decoded audio, the last few only
async function sourceAudio(src) {
  if (decoded.has(src)) { const a = decoded.get(src); decoded.delete(src); decoded.set(src, a); return a; }
  let file;
  if (files.has(src)) file = files.get(src).file;
  else if (outputs.has(src)) {
    const uri = outputs.get(src);
    const res = await fetch(native && !uri.startsWith("blob:") ? Capacitor.convertFileSrc(uri) : uri);
    if (!res.ok) throw new Ed.EditError(`The file no longer exists: ${src.split("/").pop()}`);
    file = new File([await res.blob()], src.split("/").pop());
  } else throw new Ed.EditError(`The file no longer exists: ${String(src).split("/").pop()}`);
  let a;
  try { a = await decode(file); } catch { throw new Ed.EditError(`The file could not be read (damaged or unsupported format): ${file.name}`); }
  decoded.set(src, a);
  while (decoded.size > 3) decoded.delete(decoded.keys().next().value);
  return a;
}
let editPreviewUrl = null;
async function editPreview(body) {
  const out = await Ed.render(body.project, sourceAudio);
  if (editPreviewUrl) URL.revokeObjectURL(editPreviewUrl);
  editPreviewUrl = URL.createObjectURL(new Blob([encodeWav(out.channels, out.sr, "PCM_24")], { type: "audio/wav" }));
  const n = out.channels[0].length;
  return { url: editPreviewUrl, duration: n / out.sr, sr: out.sr, channels: out.channels.length, peaks: Ed.peaks(out.channels) };
}
async function editSave(body) {
  const settings = P.resolveSettings(body);
  const out = await Ed.render(body.project, sourceAudio);
  const first = String(body.project.clips[0].source).split("/").pop().replace(/\.[^.]+$/, "");
  const enc = P.encode(out.channels, out.sr, settings.export, out.subtype);
  const name = P.renderName(settings.naming, { name: first, stem: "edit", mode: "edit", preset: "edit", workflow: "edit", format: settings.export.format, sr: enc.sr, bits: enc.subtype, index: 1 });
  const path = await saveOutput(name + P.FORMATS[settings.export.format], enc.bytes);
  log("INFO", `edit saved: ${path}`);
  return { path, duration: out.channels[0].length / out.sr };
}

// ------------------------------------------------------------------ routes
async function hardware() {
  const threads = navigator.hardwareConcurrency || 4;
  let best = { kind: "cpu", name: "on-device", memory_mb: null };
  if (Engine) { try { const i = await Engine.deviceInfo(); best = { kind: "cpu", name: i.name || "on-device", memory_mb: i.memoryMb || null }; } catch { } }
  return { os: Capacitor.getPlatform(), cpu: "on-device", cpu_threads: threads, torch_available: false, devices: [best], best, chunk_seconds: 6 };
}
const json = (o) => structuredClone(o);
async function request(path, opts = {}) {
  const method = (opts.method || "GET").toUpperCase(), body = opts.body;
  const m = (re) => path.match(re);
  let r;
  if (path === "/api/health") return { ok: true, version: VERSION };
  if (path === "/api/info") {
    await refreshModel();
    return {
      version: VERSION, hardware: await hardware(),
      models: [
        { id: "builtin", backend: "builtin", description: "Built-in centre extraction (offline, instant, preview quality)", available: true },
        { id: "builtin-speech", backend: "builtin", description: "Built-in speech-band extraction (preview quality)", available: true },
        { id: "mdx-kim2", backend: "uvr", description: MODEL.description, available: modelReady },
      ],
      workflows: ["vocals", "speech", "stems", "tools"], modes: ["fast", "balanced", "max"],
      presets: json(P.PRESETS), formats: Object.keys(P.FORMATS), naming_variables: P.NAMING_VARIABLES,
      defaults: json(P.DEFAULTS), output_dir: native ? `Documents/${OUT_DIR}` : `${OUT_DIR} (downloads)`, mobile: true,
    };
  }
  if (path === "/api/naming/preview") {
    const tpl = body.template || "{name}_{stem}", unknown = P.validateTemplate(tpl);
    return { valid: !unknown.length, unknown, example: P.renderName(tpl, { name: "My Song", stem: "vocals", mode: "max", preset: "clean-vocals", workflow: "vocals", format: "flac", sr: 44100, bits: "PCM_24", index: 1 }) };
  }
  if (path === "/api/upload") {
    const file = body.get("file"), id = `file:${++fileSeq}/${file.name}`;
    files.set(id, { file });
    return { path: id, name: file.name, size: file.size };
  }
  if (path === "/api/edit/preview") return editPreview(body);
  if (path === "/api/edit/save") return editSave(body);
  if (path === "/api/probe") {
    const entry = files.get(body.source);
    if (!entry) { // a finished output, opened in the editor
      const a = await sourceAudio(body.source);
      return { sr: a.sr, channels: a.channels.length, duration: a.channels[0].length / a.sr, subtype: a.subtype, format: a.format };
    }
    const a = await decode(entry.file);
    entry.meta = { sr: a.sr, channels: a.channels.length, duration: a.channels[0].length / a.sr, subtype: a.subtype, format: a.format };
    return entry.meta;
  }
  if (path === "/api/jobs" && method === "POST") {
    const settings = P.resolveSettings(body);
    const added = body.sources.map((src) => {
      if (!files.has(src)) throw new Error(`file not found: ${src}`);
      const job = { id: Math.random().toString(16).slice(2, 14), source: src, name: files.get(src).file.name, settings, state: "queued", progress: 0, message: "", eta: null, result: null, error: null };
      jobs.push(job); emit("added", job); return toDict(job);
    });
    setTimeout(pump, 0);
    return { jobs: added };
  }
  if (path === "/api/jobs") return { jobs: jobs.map(toDict), paused };
  if ((r = m(/^\/api\/jobs\/([^/]+)\/cancel$/))) {
    const job = jobs.find((j) => j.id === r[1]);
    if (!job || !["queued", "running"].includes(job.state)) return { ok: false };
    job.cancelRequested = true;
    if (job.state === "queued") { Object.assign(job, { state: "cancelled", message: "cancelled" }); emit("updated", job); }
    else { worker.postMessage({ type: "cancel", id: job.worker }); if (Engine) Engine.cancelSeparate().catch(() => {}); }
    return { ok: true };
  }
  if ((r = m(/^\/api\/jobs\/([^/]+)\/move$/))) {
    const i = jobs.findIndex((j) => j.id === r[1]);
    if (i >= 0) { const [j] = jobs.splice(i, 1); jobs.splice(Math.min(Math.max(i + Number(body.delta || 0), 0), jobs.length), 0, j); emit("list"); }
    return { ok: true };
  }
  if ((r = m(/^\/api\/jobs\/([^/]+)$/)) && method === "DELETE") {
    const i = jobs.findIndex((j) => j.id === r[1]);
    if (i < 0 || jobs[i].state === "running") return { ok: false };
    const [j] = jobs.splice(i, 1); emit("removed", j); return { ok: true };
  }
  if (path === "/api/jobs/reorder") {
    const order = body.order || [], front = order.map((id) => jobs.find((j) => j.id === id)).filter(Boolean);
    const rest = jobs.filter((j) => !order.includes(j.id));
    jobs.splice(0, jobs.length, ...front, ...rest); emit("list"); return { ok: true };
  }
  if (path === "/api/jobs/clear") {
    const before = jobs.length, keep = jobs.filter((j) => ["queued", "running"].includes(j.state));
    jobs.splice(0, jobs.length, ...keep); emit("list"); return { removed: before - keep.length };
  }
  if (path === "/api/queue/pause") { paused = true; emit("paused"); return { paused: true }; }
  if (path === "/api/queue/resume") { paused = false; emit("resumed"); setTimeout(pump, 0); return { paused: false }; }
  if (path === "/api/preview") return makePreview(body);
  if (path === "/api/qualitypack") { await refreshModel(); return qpStatus(); }
  if (path === "/api/qualitypack/install") { if (qp.state !== "running") installModel(); return qpStatus(); }
  if (path === "/api/qualitypack/cancel") { if (Engine) await Engine.cancelDownload().catch(() => {}); return { ok: true }; }
  if (path === "/api/logs") {
    const hw = await hardware();
    return [`Nyxora ${VERSION} (mobile, ${hw.os})`, `Device: ${hw.best.name} · ${hw.cpu_threads} threads`, `Model: ${MODEL.file} ${modelReady ? "installed" : "not installed"}`, "", ...logLines].join("\n");
  }
  if (path === "/api/logs/export") {
    const text = await request("/api/logs");
    const name = `nyxora-report-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.txt`;
    if (native) { await Filesystem.writeFile({ path: `${OUT_DIR}/${name}`, data: text, directory: Directory.Documents, encoding: Encoding.UTF8, recursive: true }); return { path: `Documents/${OUT_DIR}/${name}` }; }
    return { path: await saveOutput(name, new TextEncoder().encode(text)) };
  }
  throw new Error(`not available on this device: ${path}`);
}

window.NyxLocal = {
  request,
  subscribe(fn) { listeners.add(fn); fn({ type: "list", jobs: jobs.map(toDict), paused }); return () => listeners.delete(fn); },
};
// ------------------------------------------------------------------ updates (GitHub releases)
// Android: the new APK is downloaded inside the app (only when the user taps Install, to spare mobile data), checked
// to be Nyxora signed with the same key, and handed to Android's installer, which updates the app in place.
// iPhone/iPad: sideloaded apps cannot install updates themselves, so the release page is opened instead.
const RELEASES = "https://api.github.com/repos/tvman78/Nyxora/releases/latest";
const PLATFORM = Capacitor.getPlatform();
const newer = (a, b) => { const x = a.split(".").map(Number), y = b.split(".").map(Number); for (let i = 0; i < 3; i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) > (y[i] || 0); return false; };
let update = { state: "idle" };
const updateListeners = new Set();
const setUpdate = (patch) => {
  update = { ...update, ...patch, current: VERSION };
  updateListeners.forEach((fn) => { try { fn(update); } catch { } });
};
let checking = false;
async function checkUpdate() {
  if (!native) { setUpdate({ state: "error", error: "unsupported" }); return; }
  if (checking || update.state === "downloading") { setUpdate({}); return; }
  checking = true;
  setUpdate({ state: "checking", error: "" });
  try {
    const r = await fetch(RELEASES, { headers: { Accept: "application/vnd.github+json" } });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const rel = await r.json(), version = String(rel.tag_name || "").replace(/^v/, "");
    const apk = (rel.assets || []).find((a) => /-android\.apk$/.test(a.name));
    if (!/^\d+\.\d+\.\d+$/.test(version) || !newer(version, VERSION)) { setUpdate({ state: "none" }); return; }
    log("INFO", `update available: v${version}`);
    if (PLATFORM === "android" && Engine && apk && apk.browser_download_url.startsWith("https://github.com/tvman78/Nyxora/releases/download/")) {
      if (update.state === "downloaded" && update.version === version) { setUpdate({}); return; }
      setUpdate({ state: "manual", action: "install", version, url: apk.browser_download_url, bytes: apk.size });
    } else {
      const page = String(rel.html_url || "");
      setUpdate({ state: "manual", action: "open", version, url: page.startsWith("https://github.com/tvman78/Nyxora/") ? page : "https://github.com/tvman78/Nyxora/releases/latest" });
    }
  } catch (err) {
    log("WARNING", `update check: ${err.message || err}`);
    setUpdate({ state: "error", error: "network" });
  } finally { checking = false; }
}
async function installUpdate() {
  if (update.state === "manual" && update.action === "open") { location.href = update.url; return; } // system browser
  if (!Engine) return;
  try {
    if (update.state === "manual" && update.action === "install") {
      setUpdate({ state: "downloading", percent: 0 });
      const h = await Engine.addListener("updateProgress", (p) => setUpdate({ percent: p.percent }));
      try { await Engine.downloadUpdate({ url: update.url, bytes: update.bytes || 0 }); } finally { h.remove(); }
      setUpdate({ state: "downloaded", percent: 100, action: "install" });
      log("INFO", `update v${update.version} downloaded`);
    }
    if (update.state === "downloaded") await Engine.installUpdate();
  } catch (err) {
    log("ERROR", `update failed: ${err.message || err}`);
    setUpdate({ state: "error", error: "install" });
    setUpdate({ state: "manual", action: "install" }); // keep the banner so the user can try again
  }
}
if (native) { setTimeout(checkUpdate, 5000); setInterval(checkUpdate, 4 * 3600 * 1000); }

// Desktop-shell-like extras for app.js: tapping a finished file opens the share sheet.
window.nyxoraShell = {
  onUpdate: (fn) => updateListeners.add(fn),
  updateStatus: async () => update,
  checkUpdate: native ? async () => { await checkUpdate(); return { ok: update.state !== "error" }; } : undefined,
  installUpdate,
  reveal: async (p) => {
    const uri = outputs.get(p);
    if (!uri) return;
    if (native) await Share.share({ title: p.split("/").pop(), files: [uri] }).catch((e) => log("WARNING", `share: ${e.message}`));
    else window.open(uri, "_blank");
  },
};
document.documentElement.classList.add("mobile");
log("INFO", `Nyxora ${VERSION} mobile engine ready (${native ? Capacitor.getPlatform() : "browser"})`);
