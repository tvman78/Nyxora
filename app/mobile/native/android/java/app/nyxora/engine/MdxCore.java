package app.nyxora.engine;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;

/**
 * MDX-Net separation, the same maths as app/mobile/src/mdx.js and the desktop engine
 * (torch.stft center/reflect, periodic Hann, first 3 bins zeroed, Hann-blended overlapping chunks,
 * input scaled to peak 1.0 and back). Streams: the input file is memory-mapped and finished samples
 * go straight to the output file, so memory stays at a few MB for any song length.
 *
 * Files are interleaved stereo float32 little-endian. The output holds the primary stem (vocals);
 * the caller derives the instrumental as mix - vocals * compensate.
 */
public final class MdxCore {
    public interface Model { float[] run(float[] input) throws Exception; }
    public interface Progress { void update(int done, int total); }
    public interface Cancel { boolean cancelled(); }

    public static final class CancelledException extends Exception {
        public CancelledException() { super("cancelled"); }
    }

    private final int nFft, hop, dimF, dimT, chunk;
    private final Fft fft;
    private final double[] win, re, im, wsum;
    private final double[][] padded, acc;

    public MdxCore(int nFft, int hop, int dimF, int dimT) {
        this.nFft = nFft; this.hop = hop; this.dimF = dimF; this.dimT = dimT;
        chunk = hop * (dimT - 1);
        fft = new Fft(nFft);
        win = Fft.hannPeriodic(nFft);
        re = new double[nFft];
        im = new double[nFft];
        padded = new double[][] {new double[chunk + nFft], new double[chunk + nFft]};
        int len = nFft + hop * (dimT - 1);
        wsum = new double[len];
        for (int t = 0; t < dimT; t++) for (int i = 0; i < nFft; i++) wsum[t * hop + i] += win[i] * win[i];
        acc = new double[][] {new double[len], new double[len]};
    }

    public int chunkSize() { return chunk; }

    void forward(float[] a, float[] b, float[] out) {
        int half = nFft / 2;
        float[][] xs = {a, b};
        for (int c = 0; c < 2; c++) {
            double[] p = padded[c];
            float[] x = xs[c];
            for (int i = 0; i < chunk; i++) p[half + i] = x[i];
            for (int i = 1; i <= half; i++) { p[half - i] = x[i]; p[half + chunk - 1 + i] = x[chunk - 1 - i]; }
        }
        int plane = dimF * dimT;
        for (int t = 0; t < dimT; t++) {
            int o = t * hop;
            for (int i = 0; i < nFft; i++) { re[i] = padded[0][o + i] * win[i]; im[i] = padded[1][o + i] * win[i]; }
            fft.transform(re, im, false);
            for (int k = 0; k < dimF; k++) {
                int j = k == 0 ? 0 : nFft - k;
                double zr = re[k], zi = im[k], wr = re[j], wi = -im[j];
                int idx = k * dimT + t;
                out[idx] = (float) ((zr + wr) / 2);
                out[plane + idx] = (float) ((zi + wi) / 2);
                out[2 * plane + idx] = (float) ((zi - wi) / 2);
                out[3 * plane + idx] = (float) (-(zr - wr) / 2);
            }
        }
        for (int c = 0; c < 4; c++) java.util.Arrays.fill(out, c * plane, c * plane + 3 * dimT, 0f);
    }

    /** spec [4][dimF][dimT] -> left/right (length chunk) written into l, r. */
    void inverse(float[] spec, double[] l, double[] r) {
        int plane = dimF * dimT;
        java.util.Arrays.fill(acc[0], 0);
        java.util.Arrays.fill(acc[1], 0);
        for (int t = 0; t < dimT; t++) {
            java.util.Arrays.fill(re, 0);
            java.util.Arrays.fill(im, 0);
            for (int k = 0; k < dimF; k++) {
                int idx = k * dimT + t;
                double ar = spec[idx], br = spec[2 * plane + idx];
                double ai = k == 0 ? 0 : spec[plane + idx], bi = k == 0 ? 0 : spec[3 * plane + idx];
                re[k] += ar - bi; im[k] += ai + br;
                if (k > 0) { int j = nFft - k; re[j] += ar + bi; im[j] += -ai + br; }
            }
            fft.transform(re, im, true);
            int o = t * hop;
            for (int i = 0; i < nFft; i++) { acc[0][o + i] += re[i] / nFft * win[i]; acc[1][o + i] += im[i] / nFft * win[i]; }
        }
        int half = nFft / 2;
        for (int i = 0; i < chunk; i++) {
            double w = wsum[half + i] > 1e-11 ? wsum[half + i] : 1;
            l[i] = acc[0][half + i] / w;
            r[i] = acc[1][half + i] / w;
        }
    }

    /**
     * Separate `frames` stereo frames from inputFile into outputFile (primary stem).
     * Returns the number of model calls.
     */
    public int separate(File inputFile, File outputFile, long frames, double overlap, Model model, Progress progress, Cancel cancel) throws Exception {
        try (RandomAccessFile raf = new RandomAccessFile(inputFile, "r"); FileChannel ch = raf.getChannel();
             OutputStream out = new BufferedOutputStream(new FileOutputStream(outputFile), 1 << 20)) {
            if (ch.size() < frames * 8) throw new IOException("input is shorter than " + frames + " frames");
            FloatBuffer in = ch.map(FileChannel.MapMode.READ_ONLY, 0, frames * 8).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            return run(in, frames, out, overlap, model, progress, cancel);
        }
    }

    int run(FloatBuffer in, long frames, OutputStream out, double overlap, Model model, Progress progress, Cancel cancel) throws Exception {
        final long n = frames;
        float peak = 0;
        for (long i = 0; i < 2 * n; i++) peak = Math.max(peak, Math.abs(in.get((int) i)));
        final double gain = peak > 0 ? 1.0 / peak : 1.0;

        final int trim = nFft / 2, gen = chunk - 2 * trim;
        final long pad = gen + trim - (n % gen);
        final long total = trim + n + pad;
        final int step = (int) Math.floor((1 - overlap) * chunk);
        final int count = (int) ((total + step - 1) / step);

        // Ring accumulators: a chunk starting at s covers [s, s + chunk), and starts only increase,
        // so every sample before the current start is final and can be written out.
        final int ring = chunk;
        double[] accL = new double[ring], accR = new double[ring], div = new double[ring];
        long flushed = 0; // next padded position to emit
        float[] input = new float[4 * dimF * dimT];
        float[] a = new float[chunk], b = new float[chunk];
        double[] l = new double[chunk], r = new double[chunk];
        byte[] buf = new byte[8 * 4096];
        int bufPos = 0;

        for (int ci = 0; ci < count; ci++) {
            if (cancel != null && cancel.cancelled()) throw new CancelledException();
            long s = (long) ci * step;
            int len = (int) Math.min(chunk, total - s);
            // emit finished samples [flushed, s)
            for (; flushed < s; flushed++) {
                int k = (int) (flushed % ring);
                if (flushed >= trim && flushed < trim + n) {
                    double d = div[k];
                    float vl = (float) ((d != 0 ? accL[k] / d : 0) / gain), vr = (float) ((d != 0 ? accR[k] / d : 0) / gain);
                    bufPos = putFloat(buf, bufPos, vl);
                    bufPos = putFloat(buf, bufPos, vr);
                    if (bufPos == buf.length) { out.write(buf, 0, bufPos); bufPos = 0; }
                }
                accL[k] = 0; accR[k] = 0; div[k] = 0;
            }
            for (int i = 0; i < chunk; i++) {
                long pos = s + i - trim; // index into the original signal
                if (i < len && pos >= 0 && pos < n) {
                    a[i] = (float) (in.get((int) (2 * pos)) * gain);
                    b[i] = (float) (in.get((int) (2 * pos + 1)) * gain);
                } else { a[i] = 0; b[i] = 0; }
            }
            forward(a, b, input);
            float[] pred = model.run(input);
            inverse(pred, l, r);
            double[] w = overlap != 0 ? Fft.hannSymmetric(len) : null;
            for (int i = 0; i < len; i++) {
                double wi = w != null ? w[i] : 1;
                int k = (int) ((s + i) % ring);
                accL[k] += l[i] * wi; accR[k] += r[i] * wi; div[k] += wi;
            }
            if (progress != null) progress.update(ci + 1, count);
        }
        for (; flushed < trim + n; flushed++) {
            int k = (int) (flushed % ring);
            if (flushed >= trim) {
                double d = div[k];
                bufPos = putFloat(buf, bufPos, (float) ((d != 0 ? accL[k] / d : 0) / gain));
                bufPos = putFloat(buf, bufPos, (float) ((d != 0 ? accR[k] / d : 0) / gain));
                if (bufPos == buf.length) { out.write(buf, 0, bufPos); bufPos = 0; }
            }
        }
        out.write(buf, 0, bufPos);
        out.flush();
        return count;
    }

    private static int putFloat(byte[] b, int o, float v) {
        int bits = Float.floatToRawIntBits(v);
        b[o] = (byte) bits; b[o + 1] = (byte) (bits >> 8); b[o + 2] = (byte) (bits >> 16); b[o + 3] = (byte) (bits >> 24);
        return o + 4;
    }
}
