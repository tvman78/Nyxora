// Parity check: on-device DSP against the desktop engine's output for the same clip.
// Usage: node test/dsp-parity.mjs <dir with dsp_*.f32 and dsp_meta.json from the desktop engine>
import { readFileSync } from "node:fs";
import * as d from "../src/dsp.js";

const dir = process.argv[2];
const meta = JSON.parse(readFileSync(`${dir}/dsp_meta.json`, "utf8"));
const load = (k) => {
  const b = readFileSync(`${dir}/dsp_${k}.f32`), f = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const [n, c] = meta[k];
  return Array.from({ length: c }, (_, ci) => Float32Array.from({ length: n }, (_, i) => f[i * c + ci]));
};
const sr = meta.sr, x = load("input"), quiet = load("quiet");
function compare(name, got, ref, minCorr = 0.9999, maxLenDiff = 0) {
  const n = Math.min(got[0].length, ref[0].length);
  let dot = 0, gg = 0, rr = 0, err = 0;
  for (let c = 0; c < ref.length; c++) for (let i = 0; i < n; i++) { const a = got[c][i], b = ref[c][i]; dot += a * b; gg += a * a; rr += b * b; err += (a - b) ** 2; }
  const corr = dot / Math.sqrt(gg * rr), errDb = 10 * Math.log10(err / rr + 1e-30), lenDiff = got[0].length - ref[0].length;
  const ok = corr >= minCorr && Math.abs(lenDiff) <= maxLenDiff;
  console.log(`${ok ? "ok  " : "FAIL"} ${name.padEnd(16)} corr ${corr.toFixed(6)}  error ${errDb.toFixed(1)} dB  length ${got[0].length} vs ${ref[0].length}`);
  return ok;
}
const t0 = Date.now();
const results = [
  compare("bass boost", d.bassBoost(x, sr, 8, 90), load("bass")),
  compare("slowed 0.85", d.changeSpeed(x, sr, 0.85), load("slow")),
  compare("speed 1.25", d.changeSpeed(x, sr, 1.25), load("fast")),
  compare("lufs normalize", d.normalize(x, sr, "lufs", -14, -1), load("norm_lufs")),
  compare("limiter", d.safePeak(x.map((c) => c.map((v) => v * 3)), sr, -1), load("loud_limit"), 0.9999),
  compare("denoise", d.denoise(x, sr, 0.6), load("denoise"), 0.999),
  compare("trim silence", d.trimSilence(x.map((c) => { const o = new Float32Array(c.length + sr); o.set(c, sr); return o; }), sr), load("trim")),
  compare("remove silence", d.removeSilence(quiet, sr), load("rmsil")),
  compare("builtin vocals", (await d.builtinSeparate(x, sr, false)).vocals, load("builtin_vocals"), 0.999),
];
const lufs = d.integratedLufs(x, sr);
const lufsOk = Math.abs(lufs - meta.lufs) < 0.01;
console.log(`${lufsOk ? "ok  " : "FAIL"} integrated LUFS  ${lufs.toFixed(3)} vs ${meta.lufs.toFixed(3)}`);
const ks = d.changeSpeed(x, sr, 0.85, true), rv = d.reverb(x, sr, 0.3, 3.2);
console.log(`info keep-pitch length ${ks[0].length} (expected ${Math.round(x[0].length / 0.85)}), reverb length ${rv[0].length}, peak ${d.samplePeak(rv).toFixed(3)}`);
console.log(`done in ${Date.now() - t0} ms`);
process.exit(results.every(Boolean) && lufsOk ? 0 : 1);
