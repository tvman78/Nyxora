// On-device processing pipeline, a port of engine/nyxora/pipeline.py:
// separate -> post-process -> silent safety guards -> encode. Runs inside a Web Worker.
// Notes and progress messages use the desktop engine's English texts, which the UI translates.
import * as dsp from "./dsp.js";
import { encodeFlac, encodeWav } from "./codecs.js";

export const FORMATS = { wav: ".wav", flac: ".flac" };
export const LOSSY = new Set();
export const SPEECH_NAMES = { vocals: "speech", instrumental: "background" };
export const NAMING_VARIABLES = ["name", "stem", "mode", "preset", "workflow", "format", "sr", "bits", "date", "time", "index"];
const OVERLAP = { fast: 0.1, balanced: 0.25, max: 0.5 };

export const DEFAULTS = {
  workflow: "vocals", mode: "balanced", model: null, stems: ["vocals", "instrumental"],
  post: {
    dereverb: false, denoise: 0, residual_cleanup: false, trim_silence: false, remove_silence: false,
    bass_db: 0, bass_freq: 90, speed: 1, keep_pitch: false, reverb_mix: 0, reverb_decay: 2.6,
    normalize: "off", normalize_target: -14, ceiling_db: null,
  },
  export: { format: "wav", bit_depth: "source", sample_rate: "source", mp3_bitrate: 320, aac_bitrate: 320 },
  naming: "{name}_{stem}", output_dir: null, skip_empty: true, preset: "custom",
};

export const PRESETS = {
  "clean-vocals": { label: "Clean Vocals", settings: { workflow: "vocals", mode: "max", stems: ["vocals"], post: { dereverb: true, denoise: 0.2, normalize: "peak", normalize_target: -1.0 } } },
  "pure-instrumental": { label: "Pure Instrumental", settings: { workflow: "vocals", mode: "max", stems: ["instrumental"], post: { residual_cleanup: true } } },
  "podcast-clarity": { label: "Podcast Speech Clarity", settings: { workflow: "speech", mode: "balanced", stems: ["speech"], post: { dereverb: true, denoise: 0.6, remove_silence: true, normalize: "lufs", normalize_target: -16.0 } } },
  "quick-preview": { label: "Quick Preview", settings: { workflow: "vocals", mode: "fast", stems: ["vocals", "instrumental"] } },
  "all-stems": { label: "All Stems", settings: { workflow: "stems", mode: "max", stems: ["vocals", "drums", "bass", "guitar", "piano", "other"] } },
  "slowed-reverb": { label: "Slowed + Reverb", settings: { workflow: "tools", stems: ["mix"], post: { speed: 0.85, reverb_mix: 0.3, reverb_decay: 3.2, normalize: "peak", normalize_target: -1.0 } } },
  "bass-boost": { label: "Bass Boost", settings: { workflow: "tools", stems: ["mix"], post: { bass_db: 6.0, bass_freq: 90.0 } } },
  "nightcore": { label: "Speed Up", settings: { workflow: "tools", stems: ["mix"], post: { speed: 1.25 } } },
};

/** = JobSettings.from_dict (+ preset application). */
export function resolveSettings(body) {
  const merge = (base, over) => ({ ...base, ...over, post: { ...base.post, ...(over.post || {}) }, export: { ...base.export, ...(over.export || {}) } });
  let s = structuredClone(DEFAULTS);
  if (body.preset && body.preset !== "custom") {
    if (!PRESETS[body.preset]) throw new Error(`unknown preset: ${body.preset}`);
    s = merge(s, structuredClone(PRESETS[body.preset].settings));
    s.preset = body.preset;
    if (body.settings) s = merge(s, body.settings);
  } else if (body.settings) s = merge(s, body.settings);
  if (!["vocals", "speech", "stems", "tools"].includes(s.workflow)) throw new Error("invalid workflow");
  if (!["fast", "balanced", "max"].includes(s.mode)) throw new Error("invalid mode");
  if (!FORMATS[s.export.format]) s.export.format = "wav";
  const clamp = (v, a, b) => Math.min(Math.max(Number(v), a), b);
  s.post.speed = clamp(s.post.speed, 0.25, 4); s.post.denoise = clamp(s.post.denoise, 0, 1);
  s.post.reverb_mix = clamp(s.post.reverb_mix, 0, 1); s.post.bass_db = clamp(s.post.bass_db, -12, 18);
  if (s.post.ceiling_db != null) s.post.ceiling_db = Math.min(Number(s.post.ceiling_db), -0.1);
  return s;
}

// ------------------------------------------------------------------ naming (= naming.py)
const BAD = /[<>:"/\\|?*\x00-\x1f]/g;
const RESERVED = new Set(["CON", "PRN", "AUX", "NUL", ...[1, 2, 3, 4, 5, 6, 7, 8, 9].flatMap((i) => [`COM${i}`, `LPT${i}`])]);
export function sanitize(name) {
  let s = String(name).replace(BAD, "_").trim().replace(/^\.+|\.+$/g, "");
  if (RESERVED.has(s.toUpperCase())) s = `_${s}`;
  return s.slice(0, 180) || "output";
}
export function validateTemplate(t) {
  return [...String(t).matchAll(/\{([^{}]*)\}/g)].map((m) => m[1]).filter((n) => n && !NAMING_VARIABLES.includes(n));
}
export function renderName(template, values) {
  const now = new Date(), p = (n) => String(n).padStart(2, "0");
  const v = { date: `${now.getFullYear()}-${p(now.getMonth() + 1)}-${p(now.getDate())}`, time: `${p(now.getHours())}-${p(now.getMinutes())}-${p(now.getSeconds())}`, ...values };
  const text = String(template || "{name}_{stem}").replace(/\{([^{}]*)\}/g, (m, k) => (k in v ? String(v[k]) : m));
  return sanitize(text);
}

// ------------------------------------------------------------------ separation
const isNeural = (id) => !id.startsWith("builtin");
export function chooseModel(settings, available) {
  const notes = [];
  if (settings.workflow === "stems") notes.push("Multi-stem separation (drums, bass, guitar, piano) needs the desktop app; vocals and instrumental were separated.");
  if (settings.model && settings.model !== "mdx-kim2" && !settings.model.startsWith("builtin")) notes.push(`Model '${settings.model}' is not installed; using the best available one.`);
  const speech = settings.workflow === "speech";
  if (settings.model && settings.model.startsWith("builtin")) return [settings.model, notes];
  if (available.has("mdx-kim2")) return ["mdx-kim2", notes];
  notes.push("Quality Pack is not installed: used the built-in preview separator. Install it for studio-grade separation.");
  return [speech ? "builtin-speech" : "builtin", notes];
}

/**
 * ctx: { available: Set, mdx: async (channels, {overlap, onProgress}) => {vocals, instrumental}, progress, isCancelled }
 */
export async function separate(audio, settings, ctx) {
  if (settings.workflow === "tools") return [{ mix: audio.channels }, "none", []];
  const [model, notes] = chooseModel(settings, ctx.available);
  const sub = (a, b) => (f, m) => ctx.progress && ctx.progress(a + (b - a) * f, m);
  const run = (channels, p) => isNeural(model)
    ? ctx.mdx(channels, { overlap: OVERLAP[settings.mode], onProgress: p, isCancelled: ctx.isCancelled })
    : dsp.builtinSeparate(channels, audio.sr, model === "builtin-speech", { onProgress: p, isCancelled: ctx.isCancelled });
  const cleanup = settings.post.residual_cleanup && isNeural(model);
  let stems = await run(audio.channels, sub(0, cleanup ? 0.6 : 0.9));
  if (cleanup) {
    const residue = await run(stems.instrumental, sub(0.6, 0.9));
    stems = {
      instrumental: stems.instrumental.map((c, ci) => c.map((v, i) => v - residue.vocals[ci][i])),
      vocals: stems.vocals.map((c, ci) => c.map((v, i) => v + residue.vocals[ci][i])),
    };
    notes.push("Residual vocal cleanup applied to the instrumental.");
  }
  if (settings.workflow === "speech") stems = Object.fromEntries(Object.entries(stems).map(([k, v]) => [SPEECH_NAMES[k] || k, v]));
  ctx.progress && ctx.progress(0.9, "separation finished");
  return [stems, model, notes];
}

export function postProcess(channels, sr, settings, stem) {
  const p = settings.post, notes = [];
  const ceiling = p.ceiling_db != null ? p.ceiling_db : LOSSY.has(settings.export.format) ? -1 : -0.1;
  let out = channels;
  if (p.dereverb && ["vocals", "speech", "mix"].includes(stem)) notes.push("De-reverb is available in the desktop app; skipped on this device.");
  if (p.denoise > 0) out = dsp.denoise(out, sr, p.denoise);
  if (p.trim_silence) out = dsp.trimSilence(out, sr);
  if (p.remove_silence) out = dsp.removeSilence(out, sr);
  if (p.bass_db) out = dsp.bassBoost(out, sr, p.bass_db, p.bass_freq);
  if (Math.abs(p.speed - 1) > 1e-6) out = dsp.changeSpeed(out, sr, p.speed, p.keep_pitch);
  if (p.reverb_mix > 0) out = dsp.reverb(out, sr, p.reverb_mix, p.reverb_decay);
  if (p.normalize === "peak" || p.normalize === "lufs") {
    const target = p.normalize === "peak" ? Math.min(p.normalize_target, ceiling) : p.normalize_target;
    out = dsp.normalize(out, sr, p.normalize, target, ceiling);
  }
  out = dsp.safePeak(out, sr, ceiling); // silent clipping guard, always on
  return [out, notes];
}

function resolveSubtype(spec, source) {
  const allowed = spec.format === "flac" ? ["PCM_16", "PCM_24"] : ["PCM_16", "PCM_24", "PCM_32", "FLOAT"];
  const wanted = { 16: "PCM_16", 24: "PCM_24", 32: "PCM_32", float: "FLOAT" }[spec.bit_depth] || source;
  return allowed.includes(wanted) ? wanted : "PCM_24";
}
export function encode(channels, sr, spec, sourceSubtype) {
  if (spec.sample_rate !== "source" && Number(spec.sample_rate) !== sr) {
    channels = dsp.resample(channels, sr, Number(spec.sample_rate));
    sr = Number(spec.sample_rate);
  }
  const subtype = resolveSubtype(spec, sourceSubtype);
  const bytes = spec.format === "flac" ? encodeFlac(channels, sr, subtype) : encodeWav(channels, sr, subtype);
  return { bytes, sr, subtype };
}

/** = pipeline.run. audio: {channels, sr, subtype, name}. Returns {result, files: [{stem, name, bytes}]} */
export async function run(audio, settings, ctx, index = 1) {
  const t0 = Date.now();
  const p = (f, m) => ctx.progress && ctx.progress(f, m);
  p(0.02, "separating");
  const [stems, model, notes] = await separate(audio, settings, { ...ctx, progress: (f, m) => p(0.02 + 0.83 * f, m) });
  let wanted = settings.stems && settings.stems.length ? settings.stems : Object.keys(stems);
  if (settings.workflow === "tools") wanted = ["mix"];
  else if (settings.workflow === "speech") wanted = [...new Set(wanted.map((s) => SPEECH_NAMES[s] || s))];
  const result = { source: audio.name, model, notes, outputs: [], seconds: 0 };
  const files = [];
  for (let i = 0; i < wanted.length; i++) {
    if (ctx.isCancelled && ctx.isCancelled()) throw new Error("cancelled");
    const stem = wanted[i];
    if (!stems[stem]) { if (settings.workflow !== "stems") result.notes.push(`Stem '${stem}' is not produced by ${model}.`); continue; }
    const data = stems[stem];
    const check = settings.workflow !== "tools" ? dsp.checkStem(data, audio.channels, audio.sr) : { rms_db: dsp.rmsDb(data), relative_db: 0, active_ratio: 1, empty: false };
    if (check.empty && settings.skip_empty) {
      result.outputs.push({ stem, path: null, check, skipped: true });
      result.notes.push(`'${stem}' has no meaningful signal; no file was written.`);
      continue;
    }
    const [out, postNotes] = postProcess(data, audio.sr, settings, stem);
    for (const n of postNotes) if (!result.notes.includes(n)) result.notes.push(n);
    const enc = encode(out, audio.sr, settings.export, audio.subtype);
    const base = audio.name.replace(/\.[^.]+$/, "");
    const name = renderName(settings.naming, { name: base, stem, mode: settings.mode, preset: settings.preset, workflow: settings.workflow, format: settings.export.format, sr: enc.sr, bits: enc.subtype, index });
    files.push({ stem, name: name + FORMATS[settings.export.format], bytes: enc.bytes });
    result.outputs.push({ stem, path: null, check });
    p(0.87 + (0.13 * (i + 1)) / wanted.length, `saved ${stem}`);
  }
  result.seconds = (Date.now() - t0) / 1000;
  return { result, files };
}

/** = pipeline.preview: a short segment, every stem as 32-bit float WAV. */
export async function preview(audio, settings, start, end, ctx) {
  const sr = audio.sr, dur = audio.channels[0].length / sr;
  end = Math.min(end, dur);
  start = Math.max(0, Math.min(start, end - 0.5));
  const seg = { ...audio, channels: audio.channels.map((c) => c.slice(Math.floor(start * sr), Math.floor(end * sr))) };
  const [stems, model, notes] = await separate(seg, settings, ctx);
  const files = { original: encodeWav(seg.channels, sr, "FLOAT") };
  const checks = {};
  for (const [stem, data] of Object.entries(stems)) {
    const [out] = postProcess(data, sr, settings, stem);
    files[stem] = encodeWav(out, sr, "FLOAT");
    checks[stem] = dsp.checkStem(data, seg.channels, sr);
  }
  return { start, end, model, notes, files, checks };
}
