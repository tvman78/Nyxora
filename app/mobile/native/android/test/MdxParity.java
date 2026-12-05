import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import app.nyxora.engine.MdxCore;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.util.Collections;

/**
 * Parity check of the Android engine core on a desktop JVM: the native MDX separation against the numpy
 * reference (which matches audio-separator). Same inputs as test/mdx-parity.mjs.
 * Usage: java -cp <onnxruntime.jar>:<classes> MdxParity <model.onnx> <ref_x.f32> <ref_v.f32> <work dir>
 */
public class MdxParity {
    public static void main(String[] a) throws Exception {
        File model = new File(a[0]), x = new File(a[1]), ref = new File(a[2]), work = new File(a[3]);
        long frames = x.length() / 8;
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(Math.min(4, Runtime.getRuntime().availableProcessors()));
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        OrtSession session = env.createSession(model.getPath(), opts);
        String inName = session.getInputNames().iterator().next();
        long[] shape = {1, 4, 3072, 256};
        long[] modelNs = {0};
        MdxCore.Model run = input -> {
            long t = System.nanoTime();
            try (OnnxTensor tin = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape);
                 OrtSession.Result res = session.run(Collections.singletonMap(inName, tin))) {
                FloatBuffer fb = ((OnnxTensor) res.get(0)).getFloatBuffer();
                float[] out = new float[fb.remaining()];
                fb.get(out);
                modelNs[0] += System.nanoTime() - t;
                return out;
            }
        };
        File out = new File(work, "java_v.f32");
        long t0 = System.nanoTime();
        int calls = new MdxCore(7680, 1024, 3072, 256).separate(x, out, frames, 0.25, run,
                (d, n) -> System.out.print("\rchunk " + d + "/" + n + "   "), () -> false);
        long ms = (System.nanoTime() - t0) / 1_000_000;
        System.out.printf("%nseparated %.1f s in %d ms (%d model calls, model %d ms, dsp %d ms)%n",
                frames / 44100.0, ms, calls, modelNs[0] / 1_000_000, ms - modelNs[0] / 1_000_000);

        FloatBuffer o = ByteBuffer.wrap(Files.readAllBytes(out.toPath())).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        FloatBuffer r = ByteBuffer.wrap(Files.readAllBytes(ref.toPath())).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        if (o.remaining() != r.remaining()) { System.out.println("LENGTH MISMATCH " + o.remaining() + " vs " + r.remaining()); System.exit(1); }
        double dot = 0, ee = 0, rr = 0, err = 0;
        for (int i = 0; i < r.remaining(); i++) {
            double p = o.get(i), q = r.get(i);
            dot += p * q; ee += p * p; rr += q * q; err += (p - q) * (p - q);
        }
        double corr = dot / Math.sqrt(ee * rr), ratio = Math.sqrt(ee / rr), errDb = 10 * Math.log10(err / rr);
        System.out.printf("vocals vs reference: correlation %.6f, level ratio %.5f, error %.1f dB%n", corr, ratio, errDb);
        if (!(corr > 0.999 && Math.abs(ratio - 1) < 0.01)) { System.out.println("PARITY FAILED"); System.exit(1); }
        System.out.println("PARITY OK");
    }
}
