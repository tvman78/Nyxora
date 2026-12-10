// On-device port of engine/nyxora/editor.py: renders an editor project (clips + fades + normalize).
// Channels are planar Float32Arrays. Same rules as the desktop: 3 ms micro-fades where audio was cut or
// joined, raised-cosine fades, peak normalize to -1 dB, and the look-ahead limiter against clipping.
import * as dsp from "./dsp.js";

const EDGE_S = 0.003;
const PEAK_TARGET = -1;

export class EditError extends Error {}

export function validate(project) {
  const clips = [];
  for (const c of (project && project.clips) || []) {
    const start = Math.max(0, Number(c.start)), end = Number(c.end), gain = Math.min(Math.max(Number(c.gain_db) || 0, -60), 24);
    if (!c.source || !Number.isFinite(start) || !Number.isFinite(end)) throw new EditError("invalid clip");
    if (end - start > 1e-4) clips.push({ source: String(c.source), start, end, gain_db: gain });
  }
  if (!clips.length) throw new EditError("Nothing left to edit: the timeline is empty.");
  const num = (k) => Math.min(Math.max(Number(project[k]) || 0, 0), 600);
  return { clips: clips.slice(0, 500), fade_in: num("fade_in"), fade_out: num("fade_out"), normalize: !!project.normalize };
}

const curve = (n) => Float32Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((Math.PI * i) / Math.max(1, n - 1)));

function matchChannels(ch, n) {
  if (ch.length === n) return ch;
  if (ch.length === 1) return Array.from({ length: n }, () => ch[0]);
  if (n === 1) { const m = new Float32Array(ch[0].length); for (const c of ch) for (let i = 0; i < m.length; i++) m[i] += c[i] / ch.length; return [m]; }
  return ch.slice(0, n);
}

/** getAudio(source) -> {channels, sr, subtype}. Returns {channels, sr, subtype}. */
export async function render(project, getAudio, ceilingDb = -0.1) {
  project = validate(project);
  const loaded = [];
  for (const c of project.clips) loaded.push(await getAudio(c.source));
  const sr = loaded[0].sr, nch = Math.max(...loaded.map((a) => a.channels.length));
  const parts = [];
  project.clips.forEach((c, i) => {
    let ch = loaded[i].channels;
    if (loaded[i].sr !== sr) ch = dsp.resample(ch, loaded[i].sr, sr);
    const frames = ch[0].length;
    const s0 = Math.min(Math.round(c.start * sr), frames), s1 = Math.min(Math.round(c.end * sr), frames);
    if (s1 <= s0) return;
    const g = dsp.undb(c.gain_db);
    const seg = matchChannels(ch, nch).map((x) => { const y = x.slice(s0, s1); if (g !== 1) for (let k = 0; k < y.length; k++) y[k] *= g; return y; });
    const n = Math.min(Math.floor(EDGE_S * sr), Math.floor((s1 - s0) / 2));
    if (n > 1) {
      const r = curve(n), len = s1 - s0;
      const fadeIn = i > 0 || s0 > 0, fadeOut = i < project.clips.length - 1 || s1 < frames;
      for (const y of seg) for (let k = 0; k < n; k++) { if (fadeIn) y[k] *= r[k]; if (fadeOut) y[len - 1 - k] *= r[k]; }
    }
    parts.push(seg);
  });
  if (!parts.length) throw new EditError("Nothing left to edit: the timeline is empty.");
  const total = parts.reduce((s, p) => s + p[0].length, 0);
  let out = Array.from({ length: nch }, () => new Float32Array(total));
  let at = 0;
  for (const p of parts) { p.forEach((y, c) => out[c].set(y, at)); at += p[0].length; }
  for (const [key, rising] of [["fade_in", true], ["fade_out", false]]) {
    const n = Math.min(Math.floor(project[key] * sr), total);
    if (n > 1) {
      const r = curve(n);
      for (const y of out) for (let k = 0; k < n; k++) { if (rising) y[k] *= r[k]; else y[total - 1 - k] *= r[k]; }
    }
  }
  if (project.normalize) out = dsp.normalize(out, sr, "peak", Math.min(PEAK_TARGET, ceilingDb), ceilingDb);
  out = dsp.safePeak(out, sr, ceilingDb);
  return { channels: out, sr, subtype: loaded[0].subtype };
}

/** Waveform outline for the UI: [mins, maxs] of the loudest channel per bucket. */
export function peaks(ch, buckets = 2000) {
  const n = ch[0].length;
  if (!n) return [];
  buckets = Math.max(1, Math.min(buckets, n));
  const lo = new Array(buckets), hi = new Array(buckets);
  for (let b = 0; b < buckets; b++) {
    const i0 = Math.floor((b * n) / buckets), i1 = Math.max(i0 + 1, Math.floor(((b + 1) * n) / buckets));
    let a = 0, z = 0;
    for (let i = i0; i < i1; i++) for (const c of ch) { const v = c[i]; if (v < a) a = v; if (v > z) z = v; }
    lo[b] = Math.round(a * 1000) / 1000; hi[b] = Math.round(z * 1000) / 1000;
  }
  return [lo, hi];
}
