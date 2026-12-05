// Mixed-radix complex FFT (radix 4, 2, 3, 5 and a generic fallback), in place on Float64Arrays.
// Any length works; lengths made of 2, 3 and 5 are fast (MDX models use n_fft = 7680 = 2^9 * 3 * 5).
// Decimation in time: the input is permuted once, then butterflies combine from the smallest blocks up.

const plans = new Map();

function factorize(n) {
  const f = [];
  for (const p of [4, 2, 3, 5]) while (n % p === 0) { f.push(p); n /= p; }
  for (let p = 7; n > 1; p += 2) while (n % p === 0) { f.push(p); n /= p; }
  return f;
}

function makePlan(n) {
  const radices = factorize(n);
  const cos = new Float64Array(n), sin = new Float64Array(n);
  for (let i = 0; i < n; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = -Math.sin((2 * Math.PI * i) / n); }
  // Position of input sample i after the recursive decimation: digits of i in the radix system,
  // each scaled by the size of the sub-transform it selects.
  const perm = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let rest = i, pos = 0, m = n;
    for (const p of radices) { m /= p; pos += (rest % p) * m; rest = Math.floor(rest / p); }
    perm[i] = pos;
  }
  return { n, radices, cos, sin, perm, tr: new Float64Array(n), ti: new Float64Array(n) };
}

export function getPlan(n) {
  let p = plans.get(n);
  if (!p) { p = makePlan(n); plans.set(n, p); }
  return p;
}

/** Forward FFT in place: re/im are Float64Array(n). sign -1 = forward (e^{-i...}), +1 = inverse (unscaled). */
export function fft(re, im, inverse = false) {
  const n = re.length;
  const P = getPlan(n);
  const { radices, cos, perm, tr, ti } = P;
  const sin = P.sin;
  const sg = inverse ? -1 : 1;
  for (let i = 0; i < n; i++) { tr[perm[i]] = re[i]; ti[perm[i]] = im[i]; }
  re.set(tr); im.set(ti);
  // sizes of the sub-transforms, deepest level first
  let m = 1;
  for (let t = radices.length - 1; t >= 0; t--) {
    const p = radices[t];
    const L = p * m;
    const tw = n / L; // twiddle stride in the length-n table
    if (p === 4) {
      for (let b = 0; b < n; b += L) {
        for (let k = 0; k < m; k++) {
          const i0 = b + k, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;
          const t1 = (k * tw) % n, t2 = (2 * k * tw) % n, t3 = (3 * k * tw) % n;
          const c1 = cos[t1], s1 = sg * sin[t1], c2 = cos[t2], s2 = sg * sin[t2], c3 = cos[t3], s3 = sg * sin[t3];
          const a0r = re[i0], a0i = im[i0];
          const a1r = re[i1] * c1 - im[i1] * s1, a1i = re[i1] * s1 + im[i1] * c1;
          const a2r = re[i2] * c2 - im[i2] * s2, a2i = re[i2] * s2 + im[i2] * c2;
          const a3r = re[i3] * c3 - im[i3] * s3, a3i = re[i3] * s3 + im[i3] * c3;
          const b0r = a0r + a2r, b0i = a0i + a2i, b1r = a0r - a2r, b1i = a0i - a2i;
          const b2r = a1r + a3r, b2i = a1i + a3i;
          // (a1 - a3) * (-i) forward, * (+i) inverse
          const dr = a1r - a3r, di = a1i - a3i;
          const b3r = sg * di, b3i = -sg * dr;
          re[i0] = b0r + b2r; im[i0] = b0i + b2i;
          re[i2] = b0r - b2r; im[i2] = b0i - b2i;
          re[i1] = b1r + b3r; im[i1] = b1i + b3i;
          re[i3] = b1r - b3r; im[i3] = b1i - b3i;
        }
      }
    } else if (p === 2) {
      for (let b = 0; b < n; b += L) {
        for (let k = 0; k < m; k++) {
          const i0 = b + k, i1 = i0 + m, t1 = (k * tw) % n;
          const c = cos[t1], s = sg * sin[t1];
          const xr = re[i1] * c - im[i1] * s, xi = re[i1] * s + im[i1] * c;
          re[i1] = re[i0] - xr; im[i1] = im[i0] - xi;
          re[i0] += xr; im[i0] += xi;
        }
      }
    } else {
      // generic radix-p DFT butterfly (p = 3, 5, ...)
      const yr = new Float64Array(p), yi = new Float64Array(p);
      const wstep = n / p; // W_p^{qs} = table[(q*s*wstep) % n]
      for (let b = 0; b < n; b += L) {
        for (let k = 0; k < m; k++) {
          for (let q = 0; q < p; q++) {
            const idx = b + k + q * m, t = (q * k * tw) % n;
            const c = cos[t], s = sg * sin[t];
            yr[q] = re[idx] * c - im[idx] * s; yi[q] = re[idx] * s + im[idx] * c;
          }
          for (let s = 0; s < p; s++) {
            let ar = 0, ai = 0;
            for (let q = 0; q < p; q++) {
              const t = (q * s * wstep) % n;
              const c = cos[t], sn = sg * sin[t];
              ar += yr[q] * c - yi[q] * sn; ai += yr[q] * sn + yi[q] * c;
            }
            re[b + k + s * m] = ar; im[b + k + s * m] = ai;
          }
        }
      }
    }
    m = L;
  }
}

/** Periodic Hann window (torch.hann_window(periodic=True)). */
export function hannPeriodic(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  return w;
}

/** Symmetric Hann window (numpy.hanning). */
export function hannSymmetric(n) {
  const w = new Float64Array(n);
  if (n === 1) { w[0] = 1; return w; }
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}
