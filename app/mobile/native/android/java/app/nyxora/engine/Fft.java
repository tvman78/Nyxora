package app.nyxora.engine;

/**
 * Mixed-radix complex FFT (radix 4, 2, 3, 5 and a generic fallback), in place.
 * Same algorithm as app/mobile/src/fft.js: the input is permuted once (decimation in time), then
 * butterflies combine from the smallest blocks up. MDX models use n = 7680 = 2^9 * 3 * 5.
 */
final class Fft {
    final int n;
    private final int[] radices;
    private final double[] cos, sin;
    private final int[] perm;
    private final double[] tr, ti;

    Fft(int n) {
        this.n = n;
        int[] f = new int[64];
        int nf = 0, rest = n;
        for (int p : new int[] {4, 2, 3, 5}) while (rest % p == 0) { f[nf++] = p; rest /= p; }
        for (int p = 7; rest > 1; p += 2) while (rest % p == 0) { f[nf++] = p; rest /= p; }
        radices = java.util.Arrays.copyOf(f, nf);
        cos = new double[n];
        sin = new double[n];
        for (int i = 0; i < n; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
        perm = new int[n];
        for (int i = 0; i < n; i++) {
            int r = i, pos = 0, m = n;
            for (int p : radices) { m /= p; pos += (r % p) * m; r /= p; }
            perm[i] = pos;
        }
        tr = new double[n];
        ti = new double[n];
    }

    /** Forward (inverse=false) or unscaled inverse transform of re/im (length n), in place. */
    void transform(double[] re, double[] im, boolean inverse) {
        final double sg = inverse ? -1 : 1;
        for (int i = 0; i < n; i++) { tr[perm[i]] = re[i]; ti[perm[i]] = im[i]; }
        System.arraycopy(tr, 0, re, 0, n);
        System.arraycopy(ti, 0, im, 0, n);
        int m = 1;
        for (int t = radices.length - 1; t >= 0; t--) {
            final int p = radices[t], L = p * m, tw = n / L;
            if (p == 4) {
                for (int b = 0; b < n; b += L) {
                    for (int k = 0; k < m; k++) {
                        int i0 = b + k, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;
                        int t1 = (k * tw) % n, t2 = (2 * k * tw) % n, t3 = (3 * k * tw) % n;
                        double c1 = cos[t1], s1 = sg * sin[t1], c2 = cos[t2], s2 = sg * sin[t2], c3 = cos[t3], s3 = sg * sin[t3];
                        double a0r = re[i0], a0i = im[i0];
                        double a1r = re[i1] * c1 - im[i1] * s1, a1i = re[i1] * s1 + im[i1] * c1;
                        double a2r = re[i2] * c2 - im[i2] * s2, a2i = re[i2] * s2 + im[i2] * c2;
                        double a3r = re[i3] * c3 - im[i3] * s3, a3i = re[i3] * s3 + im[i3] * c3;
                        double b0r = a0r + a2r, b0i = a0i + a2i, b1r = a0r - a2r, b1i = a0i - a2i;
                        double b2r = a1r + a3r, b2i = a1i + a3i;
                        double dr = a1r - a3r, di = a1i - a3i;
                        double b3r = sg * di, b3i = -sg * dr;
                        re[i0] = b0r + b2r; im[i0] = b0i + b2i;
                        re[i2] = b0r - b2r; im[i2] = b0i - b2i;
                        re[i1] = b1r + b3r; im[i1] = b1i + b3i;
                        re[i3] = b1r - b3r; im[i3] = b1i - b3i;
                    }
                }
            } else if (p == 2) {
                for (int b = 0; b < n; b += L) {
                    for (int k = 0; k < m; k++) {
                        int i0 = b + k, i1 = i0 + m, t1 = (k * tw) % n;
                        double c = cos[t1], s = sg * sin[t1];
                        double xr = re[i1] * c - im[i1] * s, xi = re[i1] * s + im[i1] * c;
                        re[i1] = re[i0] - xr; im[i1] = im[i0] - xi;
                        re[i0] += xr; im[i0] += xi;
                    }
                }
            } else {
                double[] yr = new double[p], yi = new double[p];
                int wstep = n / p;
                for (int b = 0; b < n; b += L) {
                    for (int k = 0; k < m; k++) {
                        for (int q = 0; q < p; q++) {
                            int idx = b + k + q * m, tt = (int) (((long) q * k * tw) % n);
                            double c = cos[tt], s = sg * sin[tt];
                            yr[q] = re[idx] * c - im[idx] * s; yi[q] = re[idx] * s + im[idx] * c;
                        }
                        for (int s = 0; s < p; s++) {
                            double ar = 0, ai = 0;
                            for (int q = 0; q < p; q++) {
                                int tt = (int) (((long) q * s * wstep) % n);
                                double c = cos[tt], sn = sg * sin[tt];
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

    static double[] hannPeriodic(int n) {
        double[] w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
        return w;
    }

    static double[] hannSymmetric(int n) {
        double[] w = new double[n];
        if (n == 1) { w[0] = 1; return w; }
        for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1));
        return w;
    }
}
