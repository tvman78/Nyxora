// On-device DSP: a port of engine/nyxora/dsp (filters, level, effects, cleanup) and the built-in separator.
// Audio is an array of Float32Array channels at the source sample rate, like the desktop engine.
import { fft, getPlan } from "./fft.js";

const db = (x) => 20 * Math.log10(Math.max(x, 1e-12));
export const undb = (d) => 10 ** (d / 20);
const frames = (ch) => (ch.length ? ch[0].length : 0);

// ------------------------------------------------------------------ filters (RBJ cookbook)
function sos(b0, b1, b2, a0, a1, a2) { return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]; }
export function lowShelf(sr, f, g, slope = 1) {
  const A = 10 ** (g / 40), w = (2 * Math.PI * f) / sr, cw = Math.cos(w), sw = Math.sin(w);
  const al = (sw / 2) * Math.sqrt((A + 1 / A) * (1 / slope - 1) + 2), sa = 2 * Math.sqrt(A) * al;
  return sos(A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa),
    (A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa);
}
export function highShelf(sr, f, g, slope = 1) {
  const A = 10 ** (g / 40), w = (2 * Math.PI * f) / sr, cw = Math.cos(w), sw = Math.sin(w);
  const al = (sw / 2) * Math.sqrt((A + 1 / A) * (1 / slope - 1) + 2), sa = 2 * Math.sqrt(A) * al;
  return sos(A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa),
    (A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa);
}
export function peaking(sr, f, g, q = 0.9) {
  const A = 10 ** (g / 40), w = (2 * Math.PI * f) / sr, al = Math.sin(w) / (2 * q), cw = Math.cos(w);
  return sos(1 + al * A, -2 * cw, 1 - al * A, 1 + al / A, -2 * cw, 1 - al / A);
}
export function highpass(sr, f, q = 0.7071) {
  const w = (2 * Math.PI * f) / sr, al = Math.sin(w) / (2 * q), cw = Math.cos(w);
  return sos((1 + cw) / 2, -(1 + cw), (1 + cw) / 2, 1 + al, -2 * cw, 1 - al);
}
export function lowpass(sr, f, q = 0.7071) {
  const w = (2 * Math.PI * f) / sr, al = Math.sin(w) / (2 * q), cw = Math.cos(w);
  return sos((1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + al, -2 * cw, 1 - al);
}
/** Transposed direct form II, float64 state (= scipy sosfilt). Returns new Float64Array. */
function biquad(x, [b0, b1, b2, a1, a2]) {
  const y = new Float64Array(x.length);
  let z1 = 0, z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i], o = b0 * v + z1;
    z1 = b1 * v - a1 * o + z2; z2 = b2 * v - a2 * o; y[i] = o;
  }
  return y;
}
export const applyFilter = (s, ch) => ch.map((c) => Float32Array.from(biquad(c, s)));

// ------------------------------------------------------------------ level
export function samplePeak(ch) {
  let p = 0;
  for (const c of ch) for (let i = 0; i < c.length; i++) { const v = Math.abs(c[i]); if (v > p) p = v; }
  return p;
}
export function rmsDb(ch) {
  const n = frames(ch);
  if (!n) return -120;
  let s = 0;
  for (const c of ch) for (let i = 0; i < n; i++) s += c[i] * c[i];
  return db(Math.sqrt(s / (n * ch.length)));
}
export function integratedLufs(ch, sr) {
  const n = frames(ch);
  if (n < Math.floor(0.4 * sr)) return rmsDb(ch) - 0.691;
  const shelf = highShelf(sr, 1681.97, 4.0, 1.0), hp = highpass(sr, 38.13, 0.5);
  const block = Math.floor(0.4 * sr), hop = Math.floor(0.1 * sr);
  const nb = Math.floor((n - block) / hop) + 1;
  const weights = ch.length === 6 ? [1, 1, 1, 0, 1.41, 1.41] : ch.map(() => 1);
  const z = new Float64Array(nb);
  ch.forEach((c, ci) => {
    const k = biquad(biquad(c, shelf), hp);
    const cs = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) cs[i + 1] = cs[i] + k[i] * k[i];
    for (let b = 0; b < nb; b++) z[b] += (weights[ci] * (cs[b * hop + block] - cs[b * hop])) / block;
  });
  const loud = (v) => -0.691 + 10 * Math.log10(Math.max(v, 1e-12));
  const g1 = [...z].filter((v) => loud(v) > -70);
  if (!g1.length) return -70;
  const rel = -0.691 + 10 * Math.log10(g1.reduce((a, b) => a + b, 0) / g1.length) - 10;
  const g2 = g1.filter((v) => loud(v) > rel);
  if (!g2.length) return rel + 10;
  return -0.691 + 10 * Math.log10(g2.reduce((a, b) => a + b, 0) / g2.length);
}

// scipy.ndimage 1-D filters, mode "nearest": window for output i is [i - size//2 - origin, ... + size - 1]
function minFilter(x, size, origin = 0) {
  const n = x.length, out = new Float64Array(n), off = Math.floor(size / 2) + origin;
  const at = (i) => x[Math.min(n - 1, Math.max(0, i))];
  const dq = []; // indices (virtual, may be outside 0..n-1) with increasing values
  let next = -off;
  for (let i = 0; i < n; i++) {
    const lo = i - off, hi = lo + size - 1;
    while (next <= hi) { const v = at(next); while (dq.length && at(dq[dq.length - 1]) >= v) dq.pop(); dq.push(next); next++; }
    while (dq[0] < lo) dq.shift();
    out[i] = at(dq[0]);
  }
  return out;
}
function uniformFilter(x, size, origin = 0) {
  const n = x.length, out = new Float64Array(n), off = Math.floor(size / 2) + origin;
  const at = (i) => x[Math.min(n - 1, Math.max(0, i))];
  let s = 0;
  for (let j = -off; j < -off + size; j++) s += at(j);
  for (let i = 0; i < n; i++) { out[i] = s / size; s += at(i - off + size) - at(i - off); }
  return out;
}
export function limiter(ch, sr, ceilingDb = -1, lookaheadMs = 5, releaseMs = 80) {
  const ceiling = undb(ceilingDb), n = frames(ch);
  const peak = new Float64Array(n);
  for (const c of ch) for (let i = 0; i < n; i++) { const v = Math.abs(c[i]); if (v > peak[i]) peak[i] = v; }
  let pmax = 0;
  for (let i = 0; i < n; i++) if (peak[i] > pmax) pmax = peak[i];
  if (!n || pmax <= ceiling) return ch;
  const need = peak.map((p) => Math.min(1, ceiling / Math.max(p, 1e-12)));
  const la = Math.max(1, Math.floor((sr * lookaheadMs) / 1000));
  let held = minFilter(need, 2 * la + 1);
  const rel = Math.max(1, Math.floor((sr * releaseMs) / 1000));
  if (rel > 1) {
    held = minFilter(held, rel, Math.floor((rel - 1) / 2));
    const h2 = Math.max(1, Math.floor(rel / 2));
    held = uniformFilter(held, h2, Math.floor((h2 - 1) / 2));
  }
  const smooth = uniformFilter(held, la);
  return ch.map((c) => {
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++) { const v = c[i] * Math.min(smooth[i], need[i]); o[i] = Math.max(-ceiling, Math.min(ceiling, v)); }
    return o;
  });
}
export function safePeak(ch, sr, ceilingDb = -1) {
  return samplePeak(ch) <= undb(ceilingDb) ? ch : limiter(ch, sr, ceilingDb);
}
export function normalize(ch, sr, mode = "lufs", target = -14, ceilingDb = -1) {
  if (!frames(ch)) return ch;
  const gain = mode === "peak" ? undb(target) / Math.max(samplePeak(ch), 1e-12) : undb(target - integratedLufs(ch, sr));
  return safePeak(ch.map((c) => c.map((v) => v * gain)), sr, ceilingDb);
}

// ------------------------------------------------------------------ resampling (= scipy resample_poly, Kaiser 12)
function besselI0(x) {
  let s = 1, t = 1;
  for (let k = 1; k < 60; k++) { t *= (x / (2 * k)) ** 2; s += t; if (t < 1e-12 * s) break; }
  return s;
}
const gcd = (a, b) => (b ? gcd(b, a % b) : a);
export function ratio(rate, precision = 1000) { // Fraction(rate).limit_denominator(precision)
  let best = [Math.round(rate), 1], err = Math.abs(rate - best[0]);
  for (let q = 1; q <= precision; q++) {
    const p = Math.round(rate * q), e = Math.abs(rate - p / q);
    if (e < err - 1e-15) { best = [p, q]; err = e; }
  }
  const g = gcd(best[0], best[1]);
  return [best[0] / g, best[1] / g];
}
export function resamplePoly(ch, up, down, beta = 12.0) {
  const g = gcd(up, down); up /= g; down /= g;
  if (up === 1 && down === 1) return ch;
  const maxRate = Math.max(up, down), half = 10 * maxRate, L = 2 * half + 1, cutoff = 1 / maxRate;
  const h = new Float64Array(L), i0b = besselI0(beta);
  let sum = 0;
  for (let i = 0; i < L; i++) {
    const m = i - half, x = cutoff * m;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const r = (2 * i) / (L - 1) - 1;
    h[i] = cutoff * sinc * (besselI0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / i0b);
    sum += h[i];
  }
  for (let i = 0; i < L; i++) h[i] = (h[i] / sum) * up;
  return ch.map((x) => {
    const n = x.length, outN = Math.ceil((n * up) / down), y = new Float32Array(outN);
    for (let k = 0; k < outN; k++) {
      const t = k * down + half;
      let i = Math.max(0, Math.ceil((t - L + 1) / up));
      const iEnd = Math.min(n - 1, Math.floor(t / up));
      let acc = 0;
      for (; i <= iEnd; i++) acc += x[i] * h[t - i * up];
      y[k] = acc;
    }
    return y;
  });
}
export function resample(ch, srFrom, srTo) {
  if (srFrom === srTo) return ch;
  const g = gcd(srTo, srFrom);
  return resamplePoly(ch, srTo / g, srFrom / g);
}

// ------------------------------------------------------------------ effects
export function bassBoost(ch, sr, gainDb = 6, freq = 90) {
  let out = applyFilter(lowShelf(sr, freq, gainDb, 0.8), ch);
  out = applyFilter(highpass(sr, 22.0, 0.6), out);
  return safePeak(out, sr, -0.1);
}

/** WSOLA time stretch (keeps pitch). rate > 1 = faster. */
function wsola(x, sr, rate) {
  const N = Math.round(sr * 0.046) & ~1, H = N / 2, search = Math.round(sr * 0.012);
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  const outLen = Math.ceil(x.length / rate) + N;
  const y = new Float64Array(outLen), w = new Float64Array(outLen);
  let prev = 0; // input position of the last copied frame
  for (let o = 0, k = 0; o + N < outLen; o += H, k++) {
    const nominal = Math.round(o * rate);
    let best = nominal;
    if (k > 0) {
      // the natural continuation of the previous frame, matched within +-search samples
      const target = prev + H;
      let bestScore = -Infinity;
      for (let d = -search; d <= search; d += 2) {
        const p = nominal + d;
        if (p < 0 || p + N > x.length) continue;
        let s = 0;
        for (let i = 0; i < N; i += 4) { const a = x[target + i] || 0; s += a * x[p + i]; }
        if (s > bestScore) { bestScore = s; best = p; }
      }
    }
    if (best + N > x.length) break;
    for (let i = 0; i < N; i++) { y[o + i] += x[best + i] * win[i]; w[o + i] += win[i]; }
    prev = best;
  }
  const n = Math.round(x.length / rate), out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = w[i] > 1e-6 ? y[i] / w[i] : 0;
  return out;
}
export function changeSpeed(ch, sr, rate, keepPitch = false) {
  if (Math.abs(rate - 1) < 1e-6) return ch;
  if (keepPitch) return ch.map((c) => wsola(c, sr, rate));
  const [up, down] = ratio(rate);
  return resamplePoly(ch, down, up); // new length = old length / rate
}

/** Deterministic Gaussian noise (mulberry32 + Box-Muller). */
function gaussian(seed) {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => { const u = Math.max(rnd(), 1e-12), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
}
export function makeIr(sr, decayS = 2.4, predelayMs = 20, damping = 0.5, channels = 2, seed = 7) {
  const n = Math.floor(sr * decayS), gauss = gaussian(seed);
  const pre = Math.floor((sr * predelayMs) / 1000);
  const cutoff = Math.min(12000 - 9000 * damping, sr * 0.45);
  const ir = [];
  for (let c = 0; c < channels; c++) {
    const raw = new Float32Array(n);
    for (let i = 0; i < n; i++) raw[i] = gauss() * Math.exp((-6.9078 * (i / sr)) / decayS);
    const dark = biquad(raw, lowpass(sr, cutoff));
    const out = new Float32Array(pre + n);
    const ramp = Math.min(n, Math.floor(0.008 * sr));
    let energy = 0;
    for (let i = 0; i < n; i++) {
      const w = Math.min(1, Math.max(0, (i / sr / decayS) * (0.5 + damping)));
      let v = (1 - w) * raw[i] + w * dark[i];
      if (i < ramp) v *= ramp > 1 ? i / (ramp - 1) : 0;
      out[pre + i] = v; energy += v * v;
    }
    const norm = 1 / (Math.sqrt(energy) + 1e-12);
    for (let i = 0; i < out.length; i++) out[i] *= norm;
    ir.push(out);
  }
  return ir;
}
/** Linear convolution via FFT overlap-add (= scipy fftconvolve, full length). */
export function fftConvolve(x, h) {
  const outLen = x.length + h.length - 1;
  let size = 1;
  while (size < 2 * h.length) size *= 2;
  size = Math.max(size, 1 << 16);
  const block = size - h.length + 1;
  getPlan(size);
  const hr = new Float64Array(size), hi = new Float64Array(size);
  hr.set(h);
  fft(hr, hi, false);
  const y = new Float64Array(outLen), re = new Float64Array(size), im = new Float64Array(size);
  for (let s = 0; s < x.length; s += block) {
    re.fill(0); im.fill(0);
    const e = Math.min(s + block, x.length);
    for (let i = s; i < e; i++) re[i - s] = x[i];
    fft(re, im, false);
    for (let k = 0; k < size; k++) {
      const a = re[k], b = im[k];
      re[k] = a * hr[k] - b * hi[k]; im[k] = a * hi[k] + b * hr[k];
    }
    fft(re, im, true);
    const lim = Math.min(size, outLen - s);
    for (let i = 0; i < lim; i++) y[s + i] += re[i] / size;
  }
  return y;
}
export function reverb(ch, sr, mix = 0.25, decayS = 2.4, predelayMs = 20, damping = 0.5) {
  const n = frames(ch), mono = ch.length === 1;
  const src = mono ? [ch[0], ch[0]] : ch;
  const ir = makeIr(sr, decayS, predelayMs, damping, Math.max(2, src.length));
  const wet = src.map((c, i) => fftConvolve(c, ir[i]));
  let dry2 = 0, wet2 = 0;
  for (let c = 0; c < src.length; c++) for (let i = 0; i < n; i++) { dry2 += src[c][i] ** 2; wet2 += wet[c][i] ** 2; }
  const k = (Math.sqrt(dry2 / (n * src.length)) + 1e-12) / (Math.sqrt(wet2 / (n * src.length)) + 1e-12);
  const len = wet[0].length;
  let out = wet.map((w, c) => {
    const o = new Float32Array(len);
    for (let i = 0; i < len; i++) o[i] = w[i] * k * mix + (i < n ? src[c][i] * (1 - mix * 0.5) : 0);
    return o;
  });
  if (mono) { const m = new Float32Array(len); for (let i = 0; i < len; i++) m[i] = (out[0][i] + out[1][i]) / 2; out = [m]; }
  let last = -1;
  for (let i = len - 1; i >= 0 && last < 0; i--) for (const o of out) if (Math.abs(o[i]) > 1e-4) { last = i; break; }
  const keep = Math.max(last + 1, n);
  return safePeak(out.map((o) => o.slice(0, keep)), sr, -0.1);
}

// ------------------------------------------------------------------ STFT helpers (scipy.signal.stft/istft, Hann, 75% overlap)
function stftFrames(x, nper) {
  const hop = nper / 4, pad = nper / 2;
  const padded = new Float64Array(x.length + 2 * pad + nper);
  padded.set(x, pad);
  const count = Math.ceil(x.length / hop) + 1; // = scipy stft(boundary="zeros", padded=True)
  const win = new Float64Array(nper);
  for (let i = 0; i < nper; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nper);
  const bins = nper / 2 + 1, re = [], im = [];
  const fr = new Float64Array(nper), fi = new Float64Array(nper);
  for (let t = 0; t < count; t++) {
    fr.fill(0); fi.fill(0);
    for (let i = 0; i < nper; i++) fr[i] = padded[t * hop + i] * win[i];
    fft(fr, fi, false);
    re.push(Float32Array.from(fr.subarray(0, bins))); im.push(Float32Array.from(fi.subarray(0, bins)));
  }
  return { re, im, hop, pad, win, nper, bins, count, n: x.length };
}
function istftFrames(S) {
  const { re, im, hop, pad, win, nper, bins, count, n } = S;
  const len = (count - 1) * hop + nper, acc = new Float64Array(len), ws = new Float64Array(len);
  const fr = new Float64Array(nper), fi = new Float64Array(nper);
  for (let t = 0; t < count; t++) {
    fr.fill(0); fi.fill(0);
    for (let k = 0; k < bins; k++) {
      fr[k] = re[t][k]; fi[k] = k === 0 || k === bins - 1 ? 0 : im[t][k];
      if (k > 0 && k < bins - 1) { fr[nper - k] = re[t][k]; fi[nper - k] = -im[t][k]; }
    }
    fft(fr, fi, true);
    for (let i = 0; i < nper; i++) { acc[t * hop + i] += (fr[i] / nper) * win[i]; ws[t * hop + i] += win[i] * win[i]; }
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) { const w = ws[pad + i]; out[i] = w > 1e-10 ? acc[pad + i] / w : 0; }
  return out;
}
function boxFilter2d(m, fs, ts) { // uniform_filter(size=(fs, ts)), mode nearest; m[t][f]
  const T = m.length, F = m[0].length, tmp = m.map(() => new Float32Array(F)), out = m.map(() => new Float32Array(F));
  const hf = Math.floor(fs / 2), ht = Math.floor(ts / 2);
  for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) {
    let s = 0;
    for (let d = -hf; d < -hf + fs; d++) s += m[t][Math.min(F - 1, Math.max(0, f + d))];
    tmp[t][f] = s / fs;
  }
  for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) {
    let s = 0;
    for (let d = -ht; d < -ht + ts; d++) s += tmp[Math.min(T - 1, Math.max(0, t + d))][f];
    out[t][f] = s / ts;
  }
  return out;
}
const percentile = (arr, p) => {
  const s = [...arr].sort((a, b) => a - b), pos = ((s.length - 1) * p) / 100, lo = Math.floor(pos);
  return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (pos - lo);
};

// ------------------------------------------------------------------ cleanup
function frameDb(ch, sr, frameMs = 20) {
  const hop = Math.max(1, Math.floor((sr * frameMs) / 1000)), n = Math.floor(frames(ch) / hop);
  if (!n) return { levels: [-120], hop };
  const levels = new Float64Array(n);
  for (let f = 0; f < n; f++) {
    let s = 0;
    for (const c of ch) for (let i = f * hop; i < (f + 1) * hop; i++) s += c[i] * c[i];
    levels[f] = 10 * Math.log10(Math.max(s / (hop * ch.length), 1e-12));
  }
  return { levels, hop };
}
export function trimSilence(ch, sr, thresholdDb = -55, padMs = 80) {
  const { levels, hop } = frameDb(ch, sr);
  let first = -1, last = -1;
  levels.forEach((l, i) => { if (l > thresholdDb) { if (first < 0) first = i; last = i; } });
  if (first < 0) return ch.map(() => new Float32Array(0));
  const pad = Math.floor((sr * padMs) / 1000);
  const a = Math.max(0, first * hop - pad), b = Math.min(frames(ch), (last + 1) * hop + pad);
  return ch.map((c) => c.slice(a, b));
}
export function removeSilence(ch, sr, thresholdDb = -50, minGapS = 0.6, keepS = 0.25, fadeMs = 10) {
  const { levels, hop } = frameDb(ch, sr);
  const segs = [];
  let start = null;
  levels.forEach((l, i) => {
    const q = l <= thresholdDb;
    if (q && start === null) start = i;
    else if (!q && start !== null) { segs.push([start, i]); start = null; }
  });
  if (start !== null) segs.push([start, levels.length]);
  const minFrames = Math.floor((minGapS * sr) / hop);
  const cuts = segs.filter(([s, e]) => e - s >= minFrames).map(([s, e]) => [s * hop, e * hop]);
  if (!cuts.length) return ch;
  const keep = Math.floor(keepS * sr), fade = Math.max(1, Math.floor((sr * fadeMs) / 1000));
  const ranges = [];
  let pos = 0;
  for (const [a, b] of cuts) {
    const leftEnd = Math.min(b, a + Math.floor(keep / 2)), rightStart = Math.max(leftEnd, b - Math.floor(keep / 2));
    ranges.push([pos, leftEnd]); pos = rightStart;
  }
  ranges.push([pos, frames(ch)]);
  return ch.map((c) => {
    let out = c.slice(ranges[0][0], ranges[0][1]);
    for (const [a, b] of ranges.slice(1)) {
      const p = c.slice(a, b), f = Math.min(fade, out.length, p.length);
      const joined = new Float32Array(out.length + p.length - (f > 1 ? f : 0));
      if (f > 1) {
        joined.set(out.subarray(0, out.length - f));
        for (let i = 0; i < f; i++) { const r = i / (f - 1); joined[out.length - f + i] = out[out.length - f + i] * (1 - r) + p[i] * r; }
        joined.set(p.subarray(f), out.length);
      } else { joined.set(out); joined.set(p, out.length); }
      out = joined;
    }
    return out;
  });
}
/** Calls cb(t, re, im) for every STFT frame (scipy stft layout: zero boundary padding, hop = nper/4). */
function forEachFrame(x, nper, cb) {
  const hop = nper / 4, pad = nper / 2, n = x.length;
  const count = Math.ceil(n / hop) + 1; // = scipy stft(boundary="zeros", padded=True)
  const win = new Float64Array(nper);
  for (let i = 0; i < nper; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nper);
  const re = new Float64Array(nper), im = new Float64Array(nper);
  for (let t = 0; t < count; t++) {
    im.fill(0);
    for (let i = 0; i < nper; i++) { const j = t * hop + i - pad; re[i] = j >= 0 && j < n ? x[j] * win[i] : 0; }
    fft(re, im, false);
    cb(t, re, im);
  }
  return { count, win, hop, pad };
}
/**
 * Spectral gating (= desktop cleanup.denoise), streamed so memory stays small on phones:
 * pass 1 frame energies, pass 2 noise profile from the quietest frames, pass 3 smoothed mask + overlap-add.
 */
export function denoise(ch, sr, strength = 0.7, noisePercentile = 10, nper = 4096) {
  if (frames(ch) < nper) return ch;
  const bins = nper / 2 + 1;
  return ch.map((x) => {
    const n = x.length;
    const energies = [];
    forEachFrame(x, nper, (t, re, im) => {
      let s = 0;
      for (let k = 0; k < bins; k++) s += Math.hypot(re[k], im[k]);
      energies.push(s / bins);
    });
    const lim = percentile(energies, noisePercentile);
    const noise = new Float64Array(bins);
    let quiet = 0;
    forEachFrame(x, nper, (t, re, im) => {
      if (energies[t] > lim) return;
      quiet++;
      for (let k = 0; k < bins; k++) noise[k] += Math.hypot(re[k], im[k]);
    });
    if (quiet) for (let k = 0; k < bins; k++) noise[k] /= quiet;
    const floor = 10 ** (-(6 + 24 * strength) / 20);
    const T = energies.length;
    // ring buffers: spectra and frequency-smoothed masks of the last 5 frames (time smoothing = 5 frames)
    const ring = Array.from({ length: 5 }, () => ({ re: new Float32Array(bins), im: new Float32Array(bins), m: new Float32Array(bins) }));
    const hop = nper / 4, pad = nper / 2, len = (T - 1) * hop + nper;
    const acc = new Float32Array(len), ws = new Float32Array(len);
    const win = new Float64Array(nper);
    for (let i = 0; i < nper; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nper);
    const fr = new Float64Array(nper), fi = new Float64Array(nper), raw = new Float32Array(bins);
    const emit = (t) => { // output frame t once frames up to t+2 are known
      const cur = ring[t % 5];
      fr.fill(0); fi.fill(0);
      for (let k = 0; k < bins; k++) {
        let m = 0;
        for (let d = -2; d <= 2; d++) m += ring[Math.min(T - 1, Math.max(0, t + d)) % 5].m[k];
        m /= 5;
        const r = cur.re[k] * m, i = k === 0 || k === bins - 1 ? 0 : cur.im[k] * m;
        fr[k] = r; fi[k] = i;
        if (k > 0 && k < bins - 1) { fr[nper - k] = r; fi[nper - k] = -i; }
      }
      fft(fr, fi, true);
      for (let i = 0; i < nper; i++) { acc[t * hop + i] += (fr[i] / nper) * win[i]; ws[t * hop + i] += win[i] * win[i]; }
    };
    forEachFrame(x, nper, (t, re, im) => {
      const slot = ring[t % 5];
      for (let k = 0; k < bins; k++) {
        slot.re[k] = re[k]; slot.im[k] = im[k];
        const v = Math.hypot(re[k], im[k]), th = noise[k] * (1 + 2.5 * strength);
        raw[k] = floor + (1 - floor) * Math.min(1, Math.max(0, (v - th) / (v + 1e-9)));
      }
      for (let k = 0; k < bins; k++) slot.m[k] = (raw[Math.max(0, k - 1)] + raw[k] + raw[Math.min(bins - 1, k + 1)]) / 3;
      if (t === 0) { ring[1].m.set(slot.m); ring[2].m.set(slot.m); } // "nearest" edge for t-1, t-2 lookups
      if (t >= 2) emit(t - 2);
    });
    // edge: frames beyond the end repeat the last frame's mask (mode "nearest")
    for (let t = Math.max(0, T - 2); t < T; t++) emit(t);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) { const w = ws[pad + i]; out[i] = w > 1e-10 ? acc[pad + i] / w : 0; }
    return out;
  });
}
export function checkStem(stem, reference, sr, absFloor = -60, relFloor = -40, minActive = 0.01) {
  const s = rmsDb(stem), rel = s - rmsDb(reference);
  const { levels } = frameDb(stem, sr, 50);
  const thr = Math.max(absFloor, -50);
  const active = levels.length ? [...levels].filter((l) => l > thr).length / levels.length : 0;
  const r = (v, d) => Math.round(v * 10 ** d) / 10 ** d;
  return { rms_db: r(s, 2), relative_db: r(rel, 2), active_ratio: r(active, 4), empty: s < absFloor || rel < relFloor || active < minActive };
}

// ------------------------------------------------------------------ built-in separator (centre extraction)
function builtinRun(x, sr, speech) {
  const nper = 4096, n = frames(x);
  if (n < nper) return { vocals: x.map((c) => c.map((v) => v * 0.5)), instrumental: x.map((c) => c.map((v) => v * 0.5)) };
  const st = x.length >= 2 ? x : [x[0], x[0]];
  const L = stftFrames(st[0], nper), R = stftFrames(st[1], nper);
  const T = L.count, F = L.bins;
  const coh = [];
  for (let t = 0; t < T; t++) {
    const row = new Float32Array(F);
    for (let k = 0; k < F; k++) {
      const lr = L.re[t][k], li = L.im[t][k], rr = R.re[t][k], ri = R.im[t][k];
      const num = Math.hypot(lr * rr + li * ri, li * rr - lr * ri);
      row[k] = num / (0.5 * (lr * lr + li * li + rr * rr + ri * ri) + 1e-10);
    }
    coh.push(row);
  }
  const centre = boxFilter2d(coh, 3, 3);
  const [lo, hi] = speech ? [85, 7500] : [120, 12000];
  for (let t = 0; t < T; t++) for (let k = 0; k < F; k++) {
    const f = (k * sr) / nper;
    const band = Math.min(1, Math.max(0, (f - lo * 0.6) / (lo * 0.4))) * Math.min(1, Math.max(0, (hi * 1.4 - f) / (hi * 0.4)));
    const m = Math.min(1, Math.max(0, (centre[t][k] - 0.35) / 0.6)) ** 2 * band;
    L.re[t][k] *= m; L.im[t][k] *= m; R.re[t][k] *= m; R.im[t][k] *= m;
  }
  let voc = [istftFrames(L), istftFrames(R)];
  if (x.length === 1) { const m = new Float32Array(n); for (let i = 0; i < n; i++) m[i] = (voc[0][i] + voc[1][i]) / 2; voc = [m]; }
  return { vocals: voc, instrumental: x.map((c, ci) => c.map((v, i) => v - voc[ci][i])) };
}
/** = separation.base.process_chunked with equal-power crossfades. */
export async function processChunked(ch, sr, fn, { chunkS = 30, overlapS = 1, onProgress, isCancelled } = {}) {
  const n = frames(ch), chunk = Math.max(Math.floor(chunkS * sr), 1), overlap = Math.min(Math.floor(overlapS * sr), Math.floor(chunk / 2));
  if (n <= chunk) { const r = await fn(ch); onProgress && onProgress(1, "chunk 1/1"); return r; }
  const hop = chunk - overlap, starts = [];
  for (let s = 0; s < Math.max(n - overlap, 1); s += hop) starts.push(s);
  const fadeIn = new Float32Array(overlap);
  for (let i = 0; i < overlap; i++) fadeIn[i] = Math.sin((Math.PI / 2) * (overlap > 1 ? i / (overlap - 1) : 0)) ** 2;
  const result = {}, weight = new Float32Array(n);
  for (let ci = 0; ci < starts.length; ci++) {
    if (isCancelled && isCancelled()) throw new Error("cancelled");
    const s = starts[ci], e = Math.min(s + chunk, n);
    const piece = await fn(ch.map((c) => c.subarray(s, e)));
    const w = new Float32Array(e - s).fill(1);
    if (overlap && ci > 0) for (let i = 0; i < Math.min(overlap, e - s); i++) w[i] = fadeIn[i];
    if (overlap && e < n) for (let i = 0; i < overlap; i++) { const j = e - s - overlap + i; w[j] = Math.min(w[j], fadeIn[overlap - 1 - i]); }
    for (const [name, arr] of Object.entries(piece)) {
      if (!result[name]) result[name] = arr.map(() => new Float32Array(n));
      arr.forEach((a, c) => { const m = Math.min(a.length, e - s); for (let i = 0; i < m; i++) result[name][c][s + i] += a[i] * w[i]; });
    }
    for (let i = s; i < e; i++) weight[i] += w[i - s];
    onProgress && onProgress((ci + 1) / starts.length, `chunk ${ci + 1}/${starts.length}`);
  }
  for (const arr of Object.values(result)) for (const c of arr) for (let i = 0; i < n; i++) c[i] /= Math.max(weight[i], 1e-6);
  return result;
}
export function builtinSeparate(ch, sr, speech, opts) {
  return processChunked(ch, sr, (c) => builtinRun(c, sr, speech), { chunkS: 15, overlapS: 1, ...opts }); // 15 s keeps phone memory low
}
