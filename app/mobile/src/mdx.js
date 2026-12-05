// MDX-Net separation (UVR / audio-separator compatible) running an ONNX model with onnxruntime-web.
// Same maths as the desktop engine: torch.stft(center=True, reflect pad, periodic Hann), first 3 bins
// zeroed, overlapping chunks blended with a Hann window, instrumental = mix - vocals * compensate.
// The input is scaled to a peak of 1.0 before the model and scaled back afterwards (as on desktop).
import { fft, hannPeriodic, hannSymmetric } from "./fft.js";

export const MDX_MODELS = {
  "mdx-kim2": {
    file: "Kim_Vocal_2.onnx",
    url: "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
    bytes: 66759214,
    nFft: 7680, hop: 1024, dimF: 3072, dimT: 256, compensate: 1.009, primary: "vocals",
    description: "MDX-Net Kim Vocal 2 (on-device)",
  },
};

class Stft {
  constructor(nFft, hop, dimF, dimT) {
    Object.assign(this, { nFft, hop, dimF, dimT });
    this.chunk = hop * (dimT - 1);
    this.win = hannPeriodic(nFft);
    this.re = new Float64Array(nFft);
    this.im = new Float64Array(nFft);
    this.padded = [new Float64Array(this.chunk + nFft), new Float64Array(this.chunk + nFft)];
    // inverse: window-square envelope (identical for every chunk)
    const len = nFft + hop * (dimT - 1);
    this.wsum = new Float64Array(len);
    for (let t = 0; t < dimT; t++) for (let i = 0; i < nFft; i++) this.wsum[t * hop + i] += this.win[i] * this.win[i];
    this.acc = [new Float64Array(len), new Float64Array(len)];
  }

  /** a, b: Float32Array(chunk) left/right -> Float32Array(4*dimF*dimT) laid out [c][f][t]. */
  forward(a, b, out) {
    const { nFft, hop, dimF, dimT, win, re, im, chunk } = this;
    const half = nFft / 2;
    const pads = this.padded;
    [a, b].forEach((x, c) => {
      const p = pads[c];
      for (let i = 0; i < chunk; i++) p[half + i] = x[i];
      for (let i = 1; i <= half; i++) { p[half - i] = x[i]; p[half + chunk - 1 + i] = x[chunk - 1 - i]; } // reflect
    });
    const plane = dimF * dimT;
    for (let t = 0; t < dimT; t++) {
      const o = t * hop;
      for (let i = 0; i < nFft; i++) { re[i] = pads[0][o + i] * win[i]; im[i] = pads[1][o + i] * win[i]; }
      fft(re, im, false);
      // Two real transforms from one complex: A[k] = (Z[k] + conj Z[n-k]) / 2, B[k] = (Z[k] - conj Z[n-k]) / 2i
      for (let k = 0; k < dimF; k++) {
        const j = k === 0 ? 0 : nFft - k;
        const zr = re[k], zi = im[k], wr = re[j], wi = -im[j];
        const idx = k * dimT + t;
        out[idx] = (zr + wr) / 2; out[plane + idx] = (zi + wi) / 2;           // left  re, im
        out[2 * plane + idx] = (zi - wi) / 2; out[3 * plane + idx] = -(zr - wr) / 2; // right re, im
      }
    }
    for (let c = 0; c < 4; c++) for (let k = 0; k < 3; k++) out.fill(0, c * plane + k * dimT, c * plane + (k + 1) * dimT);
    return out;
  }

  /** spec [4][dimF][dimT] -> two Float64Array(chunk) (left, right) */
  inverse(spec) {
    const { nFft, hop, dimF, dimT, win, re, im, wsum, acc, chunk } = this;
    const plane = dimF * dimT;
    acc[0].fill(0); acc[1].fill(0);
    for (let t = 0; t < dimT; t++) {
      re.fill(0); im.fill(0);
      // Z = A + iB with A, B Hermitian-extended: real ifft parts give left, imaginary parts give right
      for (let k = 0; k < dimF; k++) {
        const idx = k * dimT + t;
        const ar = spec[idx], br = spec[2 * plane + idx];
        // irfft ignores the imaginary part of the DC bin; keep it out of the packed transform too
        const ai = k === 0 ? 0 : spec[plane + idx], bi = k === 0 ? 0 : spec[3 * plane + idx];
        re[k] += ar - bi; im[k] += ai + br;
        if (k > 0) { const j = nFft - k; re[j] += ar + bi; im[j] += -ai + br; }
      }
      fft(re, im, true);
      const o = t * hop;
      for (let i = 0; i < nFft; i++) { acc[0][o + i] += (re[i] / nFft) * win[i]; acc[1][o + i] += (im[i] / nFft) * win[i]; }
    }
    const half = nFft / 2;
    const L = new Float64Array(chunk), R = new Float64Array(chunk);
    for (let i = 0; i < chunk; i++) {
      const w = wsum[half + i] > 1e-11 ? wsum[half + i] : 1;
      L[i] = acc[0][half + i] / w; R[i] = acc[1][half + i] / w;
    }
    return [L, R];
  }
}

/**
 * Separate the primary stem (vocals) of a stereo or mono signal.
 * channels: Float32Array[] (1 or 2), run: async (Float32Array input) => Float32Array output (model call).
 * Returns { vocals: Float32Array[], instrumental: Float32Array[] } with the input's channel count.
 */
export async function mdxSeparate(channels, run, cfg, { overlap = 0.25, onProgress, isCancelled } = {}) {
  const { nFft, hop, dimF, dimT, compensate } = cfg;
  const n = channels[0].length;
  const src = channels.length >= 2 ? channels.slice(0, 2) : [channels[0], channels[0]];
  let peak = 0;
  for (const c of src) for (let i = 0; i < n; i++) { const v = Math.abs(c[i]); if (v > peak) peak = v; }
  const gain = peak > 0 ? 1 / peak : 1;

  const st = new Stft(nFft, hop, dimF, dimT);
  const chunk = st.chunk, trim = nFft / 2, gen = chunk - 2 * trim;
  const pad = gen + trim - (n % gen);
  const total = trim + n + pad;
  const mix = [new Float32Array(total), new Float32Array(total)];
  for (let c = 0; c < 2; c++) for (let i = 0; i < n; i++) mix[c][trim + i] = src[c][i] * gain;
  const step = Math.floor((1 - overlap) * chunk);
  const result = [new Float64Array(total), new Float64Array(total)];
  const div = new Float64Array(total);
  const input = new Float32Array(4 * dimF * dimT);
  const a = new Float32Array(chunk), b = new Float32Array(chunk);
  const starts = [];
  for (let i = 0; i < total; i += step) starts.push(i);

  for (let ci = 0; ci < starts.length; ci++) {
    if (isCancelled && isCancelled()) throw new Error("cancelled");
    const s = starts[ci];
    const end = Math.min(s + chunk, total);
    a.fill(0); b.fill(0);
    a.set(mix[0].subarray(s, end)); b.set(mix[1].subarray(s, end));
    st.forward(a, b, input);
    const pred = await run(input);
    const [L, R] = st.inverse(pred);
    const w = overlap !== 0 ? hannSymmetric(end - s) : null;
    for (let i = 0; i < end - s; i++) {
      const wi = w ? w[i] : 1;
      result[0][s + i] += L[i] * wi; result[1][s + i] += R[i] * wi; div[s + i] += wi;
    }
    if (onProgress) onProgress((ci + 1) / starts.length, `chunk ${ci + 1}/${starts.length}`);
  }

  const voc = [new Float32Array(n), new Float32Array(n)];
  const inst = [new Float32Array(n), new Float32Array(n)];
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < n; i++) {
      const d = div[trim + i];
      const v = (d !== 0 ? result[c][trim + i] / d : 0) / gain;
      voc[c][i] = v;
      inst[c][i] = src[c][i] - v * compensate;
    }
  }
  if (channels.length === 1) {
    const mono = (x) => { const m = new Float32Array(n); for (let i = 0; i < n; i++) m[i] = (x[0][i] + x[1][i]) / 2; return [m]; };
    return { vocals: mono(voc), instrumental: mono(inst) };
  }
  return { vocals: voc, instrumental: inst };
}

/** Wrap an onnxruntime-web InferenceSession as the `run` callback used by mdxSeparate. */
export function sessionRunner(ort, session, cfg) {
  const dims = [1, 4, cfg.dimF, cfg.dimT];
  const inName = session.inputNames[0], outName = session.outputNames[0];
  return async (input) => {
    const res = await session.run({ [inName]: new ort.Tensor("float32", input, dims) });
    const out = res[outName];
    const data = out.data instanceof Float32Array ? out.data : await out.getData();
    if (out.dispose) out.dispose();
    return data;
  };
}
