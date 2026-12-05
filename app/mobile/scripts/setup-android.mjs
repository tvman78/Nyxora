// Prepares the generated Capacitor Android project (after `npx cap add android`):
// adds the native NyxEngine plugin, onnxruntime-android, version numbers and storage settings.
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = join(dirname(fileURLToPath(import.meta.url)), "..");
const android = join(here, "android", "app");
if (!existsSync(android)) throw new Error("run `npx cap add android` first");
const config = JSON.parse(readFileSync(join(here, "capacitor.config.json"), "utf8"));
const version = JSON.parse(readFileSync(join(here, "package.json"), "utf8")).version;
const ORT = "1.32.0";

// 1. plugin sources
const pluginDir = join(android, "src", "main", "java", "app", "nyxora", "engine");
mkdirSync(pluginDir, { recursive: true });
for (const f of ["Fft.java", "MdxCore.java", "NyxEnginePlugin.java"]) cpSync(join(here, "native", "android", "java", "app", "nyxora", "engine", f), join(pluginDir, f));

// 2. register the plugin in MainActivity
const pkg = config.appId;
const activity = join(android, "src", "main", "java", ...pkg.split("."), "MainActivity.java");
writeFileSync(activity, `package ${pkg};

import android.os.Bundle;
import app.nyxora.engine.NyxEnginePlugin;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(NyxEnginePlugin.class);
        super.onCreate(savedInstanceState);
    }
}
`);

// 3. gradle: onnxruntime, ABIs (phones only; compressed native libraries keep the APK small), version
const gradlePath = join(android, "build.gradle");
let gradle = readFileSync(gradlePath, "utf8");
const [maj, min, pat] = version.split(".").map(Number);
gradle = gradle
  .replace(/versionCode \d+/, `versionCode ${maj * 10000 + min * 100 + pat}`)
  .replace(/versionName "[^"]*"/, `versionName "${version}"`)
  .replace(/defaultConfig \{/, `defaultConfig {\n        ndk { abiFilters "arm64-v8a", "armeabi-v7a" }`)
  .replace(/android \{/, `android {\n    packaging { jniLibs { useLegacyPackaging true } }`)
  .replace(/dependencies \{/, `dependencies {\n    implementation "com.microsoft.onnxruntime:onnxruntime-android:${ORT}"`);
if (!gradle.includes("onnxruntime-android")) throw new Error("could not patch app/build.gradle");
writeFileSync(gradlePath, gradle);

// 4. manifest: saving to Documents on Android 9-10, more memory for long songs
const manifestPath = join(android, "src", "main", "AndroidManifest.xml");
let manifest = readFileSync(manifestPath, "utf8");
manifest = manifest.replace(/<application/, '<application\n        android:largeHeap="true"\n        android:requestLegacyExternalStorage="true"');
if (!manifest.includes("WRITE_EXTERNAL_STORAGE"))
  manifest = manifest.replace(/<\/manifest>/, '    <uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE" android:maxSdkVersion="29" />\n</manifest>');
// in-app updates: Android asks the user before installing the downloaded APK
if (!manifest.includes("REQUEST_INSTALL_PACKAGES"))
  manifest = manifest.replace(/<\/manifest>/, '    <uses-permission android:name="android.permission.REQUEST_INSTALL_PACKAGES" />\n</manifest>');
writeFileSync(manifestPath, manifest);
console.log(`Android project ready: ${pkg} ${version}, onnxruntime-android ${ORT}`);
