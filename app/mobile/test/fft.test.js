import { test } from "node:test";
import assert from "node:assert/strict";
import { fft } from "../src/fft.js";

function naive(re, im, inverse) {
  const n = re.length, or = new Float64Array(n), oi = new Float64Array(n), sg = inverse ? 1 : -1;
  for (let k = 0; k < n; k++) {
    let ar = 0, ai = 0;
    for (let t = 0; t < n; t++) {
      const a = (sg * 2 * Math.PI * ((k * t) % n)) / n;
      ar += re[t] * Math.cos(a) - im[t] * Math.sin(a);
      ai += re[t] * Math.sin(a) + im[t] * Math.cos(a);
    }
    or[k] = ar; oi[k] = ai;
  }
  return [or, oi];
}

for (const n of [1, 2, 3, 4, 5, 8, 12, 30, 60, 64, 120, 240, 960, 7680, 49, 14]) {
  test(`fft matches the DFT for n=${n}`, () => {
    for (const inverse of [false, true]) {
      const re = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 1.7) + (i % 3) * 0.1);
      const im = Float64Array.from({ length: n }, (_, i) => Math.cos(i * 0.3) * 0.5);
      const [er, ei] = naive(re, im, inverse);
      fft(re, im, inverse);
      let err = 0, mag = 0;
      for (let i = 0; i < n; i++) { err = Math.max(err, Math.abs(re[i] - er[i]), Math.abs(im[i] - ei[i])); mag = Math.max(mag, Math.abs(er[i])); }
      assert.ok(err <= 1e-9 * Math.max(1, mag), `n=${n} inverse=${inverse} err=${err}`);
    }
  });
}
