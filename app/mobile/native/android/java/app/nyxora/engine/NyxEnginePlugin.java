package app.nyxora.engine;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;

import androidx.core.content.FileProvider;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * Native separation engine for the Android app. The web layer writes raw float32 audio to the cache
 * folder, this plugin runs the MDX model with onnxruntime-android and writes the result back as a file.
 * Models are downloaded on demand into the app's private storage.
 */
@CapacitorPlugin(name = "NyxEngine")
public class NyxEnginePlugin extends Plugin {
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final ExecutorService downloader = Executors.newSingleThreadExecutor();
    private final AtomicBoolean cancelSeparate = new AtomicBoolean();
    private final AtomicBoolean cancelDownload = new AtomicBoolean();
    private OrtEnvironment env;
    private OrtSession session;
    private String sessionFile;

    private File modelDir() {
        File d = new File(getContext().getFilesDir(), "models");
        d.mkdirs();
        return d;
    }

    private static File toFile(String uriOrPath) {
        if (uriOrPath.startsWith("file:")) return new File(Uri.parse(uriOrPath).getPath());
        return new File(uriOrPath);
    }

    private static String safeName(String name) {
        if (name == null || !name.matches("[A-Za-z0-9._-]+")) throw new IllegalArgumentException("invalid model name");
        return name;
    }

    @PluginMethod
    public void modelStatus(PluginCall call) {
        try {
            File f = new File(modelDir(), safeName(call.getString("file")));
            long want = call.getLong("bytes", 0L);
            JSObject r = new JSObject();
            r.put("installed", f.isFile() && (want <= 0 || f.length() == want));
            r.put("path", f.getAbsolutePath());
            call.resolve(r);
        } catch (Exception e) {
            call.reject(e.getMessage());
        }
    }

    @PluginMethod
    public void downloadModel(PluginCall call) {
        final String url = call.getString("url");
        final long bytes = call.getLong("bytes", 0L);
        final String name;
        try {
            name = safeName(call.getString("file"));
            if (url == null || !url.startsWith("https://github.com/")) throw new IllegalArgumentException("models are only downloaded from GitHub");
        } catch (Exception e) {
            call.reject(e.getMessage());
            return;
        }
        cancelDownload.set(false);
        downloader.execute(() -> {
            File target = new File(modelDir(), name), part = new File(modelDir(), name + ".part");
            try {
                long have = part.isFile() ? part.length() : 0;
                if (bytes > 0 && have > bytes) { part.delete(); have = 0; }
                HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                c.setConnectTimeout(20000);
                c.setReadTimeout(60000);
                c.setInstanceFollowRedirects(true);
                if (have > 0) c.setRequestProperty("Range", "bytes=" + have + "-");
                int code = c.getResponseCode();
                if (code == 200) have = 0; // server ignored the range: start over
                else if (code != 206) throw new Exception("download failed: HTTP " + code);
                long total = bytes > 0 ? bytes : have + Math.max(0, c.getContentLengthLong());
                long last = 0;
                try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(part, have > 0)) {
                    byte[] buf = new byte[1 << 16];
                    long got = have;
                    for (int n; (n = in.read(buf)) > 0; ) {
                        if (cancelDownload.get()) throw new MdxCore.CancelledException();
                        out.write(buf, 0, n);
                        got += n;
                        long now = System.currentTimeMillis();
                        if (now - last > 250) {
                            last = now;
                            JSObject p = new JSObject();
                            p.put("received", got);
                            p.put("percent", total > 0 ? Math.min(100, got * 100 / total) : 0);
                            notifyListeners("modelProgress", p);
                        }
                    }
                }
                if (bytes > 0 && part.length() != bytes) throw new Exception("download incomplete (" + part.length() + " of " + bytes + " bytes)");
                // check the file loads before declaring it installed
                OrtSession.SessionOptions o = new OrtSession.SessionOptions();
                OrtEnvironment.getEnvironment().createSession(part.getAbsolutePath(), o).close();
                target.delete();
                if (!part.renameTo(target)) throw new Exception("could not move the model into place");
                JSObject r = new JSObject();
                r.put("path", target.getAbsolutePath());
                call.resolve(r);
            } catch (MdxCore.CancelledException e) {
                call.reject("cancelled");
            } catch (Exception e) {
                if (e instanceof ai.onnxruntime.OrtException) part.delete(); // corrupt file: do not resume it
                call.reject(String.valueOf(e.getMessage()));
            }
        });
    }

    @PluginMethod
    public void cancelDownload(PluginCall call) {
        cancelDownload.set(true);
        call.resolve();
    }

    private synchronized OrtSession session(File model) throws Exception {
        if (session != null && model.getAbsolutePath().equals(sessionFile)) return session;
        if (session != null) { session.close(); session = null; }
        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions o = new OrtSession.SessionOptions();
        o.setIntraOpNumThreads(Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        session = env.createSession(model.getAbsolutePath(), o);
        sessionFile = model.getAbsolutePath();
        return session;
    }

    @PluginMethod
    public void separate(PluginCall call) {
        cancelSeparate.set(false);
        worker.execute(() -> {
            try {
                File in = toFile(call.getString("input")), out = toFile(call.getString("output"));
                File cache = getContext().getCacheDir().getCanonicalFile();
                if (!in.getCanonicalPath().startsWith(cache.getPath()) || !out.getCanonicalPath().startsWith(cache.getPath()))
                    throw new IllegalArgumentException("audio files must be in the app cache");
                File model = new File(modelDir(), safeName(call.getString("model")));
                if (!model.isFile()) throw new IllegalStateException("model is not installed");
                long frames = call.getLong("frames", 0L);
                int nFft = call.getInt("nFft", 7680), hop = call.getInt("hop", 1024), dimF = call.getInt("dimF", 3072), dimT = call.getInt("dimT", 256);
                double overlap = call.getDouble("overlap", 0.25);
                OrtSession s = session(model);
                String inName = s.getInputNames().iterator().next();
                long[] shape = {1, 4, dimF, dimT};
                long t0 = System.nanoTime();
                MdxCore.Model run = input -> {
                    try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape);
                         OrtSession.Result r = s.run(Collections.singletonMap(inName, t))) {
                        FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
                        float[] o = new float[fb.remaining()];
                        fb.get(o);
                        return o;
                    }
                };
                new MdxCore(nFft, hop, dimF, dimT).separate(in, out, frames, overlap, run, (done, total) -> {
                    JSObject p = new JSObject();
                    p.put("fraction", (double) done / total);
                    p.put("message", "chunk " + done + "/" + total);
                    notifyListeners("mdxProgress", p);
                }, cancelSeparate::get);
                JSObject r = new JSObject();
                r.put("output", Uri.fromFile(out).toString());
                r.put("seconds", (System.nanoTime() - t0) / 1e9);
                r.put("device", "cpu x" + Math.min(4, Runtime.getRuntime().availableProcessors()));
                call.resolve(r);
            } catch (MdxCore.CancelledException e) {
                call.reject("cancelled");
            } catch (OutOfMemoryError e) {
                call.reject("not enough memory on this device");
            } catch (Exception e) {
                call.reject(String.valueOf(e.getMessage()));
            }
        });
    }

    @PluginMethod
    public void cancelSeparate(PluginCall call) {
        cancelSeparate.set(true);
        call.resolve();
    }

    // ------------------------------------------------------------------ app updates (APK from GitHub releases)
    private File updateFile() {
        File d = new File(getContext().getCacheDir(), "updates");
        d.mkdirs();
        return new File(d, "Nyxora-update.apk");
    }

    @SuppressWarnings("deprecation")
    private static java.util.Set<String> signatures(PackageInfo info) {
        java.util.Set<String> out = new java.util.HashSet<>();
        android.content.pm.Signature[] sigs;
        if (Build.VERSION.SDK_INT >= 28 && info.signingInfo != null) {
            sigs = info.signingInfo.hasMultipleSigners() ? info.signingInfo.getApkContentsSigners() : info.signingInfo.getSigningCertificateHistory();
        } else {
            sigs = info.signatures;
        }
        if (sigs != null) for (android.content.pm.Signature s : sigs) out.add(s.toCharsString());
        return out;
    }

    @SuppressWarnings("deprecation")
    private PackageInfo packageInfo(String archive) throws Exception {
        PackageManager pm = getContext().getPackageManager();
        int flags = Build.VERSION.SDK_INT >= 28 ? PackageManager.GET_SIGNING_CERTIFICATES : PackageManager.GET_SIGNATURES;
        PackageInfo info = archive == null ? pm.getPackageInfo(getContext().getPackageName(), flags) : pm.getPackageArchiveInfo(archive, flags);
        if (info != null && archive != null && signatures(info).isEmpty()) info = pm.getPackageArchiveInfo(archive, PackageManager.GET_SIGNATURES);
        if (info == null) throw new Exception("not a valid app package");
        return info;
    }

    @PluginMethod
    public void downloadUpdate(PluginCall call) {
        final String url = call.getString("url");
        final long bytes = call.getLong("bytes", 0L);
        if (url == null || !url.startsWith("https://github.com/tvman78/Nyxora/releases/download/")) {
            call.reject("updates are only downloaded from the Nyxora GitHub releases");
            return;
        }
        downloader.execute(() -> {
            File target = updateFile();
            try {
                target.delete();
                HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                c.setConnectTimeout(20000);
                c.setReadTimeout(60000);
                c.setInstanceFollowRedirects(true);
                if (c.getResponseCode() != 200) throw new Exception("download failed: HTTP " + c.getResponseCode());
                long total = bytes > 0 ? bytes : Math.max(1, c.getContentLengthLong());
                long got = 0, last = 0;
                try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(target)) {
                    byte[] buf = new byte[1 << 16];
                    for (int n; (n = in.read(buf)) > 0; ) {
                        out.write(buf, 0, n);
                        got += n;
                        long now = System.currentTimeMillis();
                        if (now - last > 250) {
                            last = now;
                            JSObject p = new JSObject();
                            p.put("received", got);
                            p.put("percent", Math.min(99, got * 100 / total));
                            notifyListeners("updateProgress", p);
                        }
                    }
                }
                if (bytes > 0 && target.length() != bytes) throw new Exception("download incomplete (" + target.length() + " of " + bytes + " bytes)");
                // Only hand Android an APK of this same app, signed with this app's key.
                PackageInfo mine = packageInfo(null), next = packageInfo(target.getAbsolutePath());
                if (!mine.packageName.equals(next.packageName)) throw new Exception("the download is a different app");
                java.util.Set<String> a = signatures(mine), b = signatures(next);
                if (a.isEmpty() || !a.equals(b)) throw new Exception("the download is not signed with the Nyxora key");
                JSObject r = new JSObject();
                r.put("path", target.getAbsolutePath());
                r.put("version", next.versionName);
                call.resolve(r);
            } catch (Exception e) {
                target.delete();
                call.reject(String.valueOf(e.getMessage()));
            }
        });
    }

    @PluginMethod
    public void installUpdate(PluginCall call) {
        try {
            File apk = updateFile();
            if (!apk.isFile()) throw new Exception("no downloaded update");
            Uri uri = FileProvider.getUriForFile(getContext(), getContext().getPackageName() + ".fileprovider", apk);
            Intent intent = new Intent(Intent.ACTION_VIEW);
            intent.setDataAndType(uri, "application/vnd.android.package-archive");
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
            // Android asks the user to confirm (and, the first time, to allow installs from Nyxora).
            getContext().startActivity(intent);
            call.resolve();
        } catch (Exception e) {
            call.reject(String.valueOf(e.getMessage()));
        }
    }

    @PluginMethod
    public void deviceInfo(PluginCall call) {
        ActivityManager am = (ActivityManager) getContext().getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        JSObject r = new JSObject();
        r.put("name", Build.MANUFACTURER + " " + Build.MODEL);
        r.put("memoryMb", mi.totalMem / (1024 * 1024));
        r.put("cores", Runtime.getRuntime().availableProcessors());
        r.put("abi", Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "");
        call.resolve(r);
    }
}
