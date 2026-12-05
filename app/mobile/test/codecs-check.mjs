// Writes WAV/FLAC files from a known signal so an independent decoder (libsndfile via Python) can verify them,
// and checks header sniffing. Usage: node test/codecs-check.mjs <out dir> <some.mp3|wav files...>
import { readFileSync, writeFileSync } from "node:fs";
import { encodeFlac, encodeWav, sniff } from "../src/codecs.js";

const [dir, ...samples] = process.argv.slice(2);
const sr = 44100, n = sr * 3 + 1234;
const L = new Float32Array(n), R = new Float32Array(n);
for (let i = 0; i < n; i++) {
  L[i] = 0.6 * Math.sin((2 * Math.PI * 440 * i) / sr) + 0.05 * Math.sin(i * 0.37);
  R[i] = i < sr ? 0 : 0.4 * Math.sin((2 * Math.PI * 660 * i) / sr) * Math.exp(-i / sr); // silence, then decay
}
const ch = [L, R];
for (const st of ["PCM_16", "PCM_24", "PCM_32", "FLOAT"]) writeFileSync(`${dir}/t_${st}.wav`, encodeWav(ch, sr, st));
for (const st of ["PCM_16", "PCM_24"]) {
  const t = Date.now(), b = encodeFlac(ch, sr, st);
  writeFileSync(`${dir}/t_${st}.flac`, b);
  console.log(`flac ${st}: ${b.length} bytes (wav ${n * 2 * (st === "PCM_16" ? 2 : 3)}) in ${Date.now() - t} ms`);
}
writeFileSync(`${dir}/t_src.f32`, Buffer.from(new Float32Array(n * 2).map((_, i) => ch[i % 2][i >> 1]).buffer));
for (const f of [`${dir}/t_PCM_24.wav`, `${dir}/t_PCM_16.flac`, ...samples]) {
  const s = sniff(readFileSync(f).subarray(0, 1 << 20));
  console.log(`sniff ${f.split(/[\\/]/).pop()}: ${JSON.stringify(s)}`);
}
