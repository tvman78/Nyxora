// Prepares the generated Capacitor iOS project (after `npx cap add ios --packagemanager CocoaPods`), on a Mac:
// version numbers, minimum iOS and Files-app access to saved results.
//
// By default the app separates with onnxruntime-web (bundled by `node build.mjs --wasm`). The native Swift engine in
// native/ios is added only with NYX_IOS_NATIVE=1: its onnxruntime-objc pod downloads from download.onnxruntime.ai,
// whose TLS certificate was invalid (December 2026), and we do not ship onnxruntime builds from unofficial sources.
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = join(dirname(fileURLToPath(import.meta.url)), "..");
const app = join(here, "ios", "App");
if (!existsSync(app)) throw new Error("run `npx cap add ios --packagemanager CocoaPods` first");
const version = JSON.parse(readFileSync(join(here, "package.json"), "utf8")).version;
const NATIVE = process.env.NYX_IOS_NATIVE === "1";
const ORT = "1.30.0";
const SOURCES = ["Fft.swift", "MdxCore.swift", "NyxEnginePlugin.swift", "NyxViewController.swift"];
// WebAssembly SIMD (needed by onnxruntime-web) arrived in iOS 16.4; the native engine needs 15.1.
const MIN_IOS = NATIVE ? "15.1" : "16.4";

const patch = (file, edit) => {
  const before = readFileSync(file, "utf8"), after = edit(before);
  if (after === before) throw new Error(`could not patch ${file}`);
  writeFileSync(file, after);
};

if (NATIVE) {
  // plugin sources, added to the App target with the xcodeproj gem (ships with CocoaPods)
  for (const f of SOURCES) cpSync(join(here, "native", "ios", f), join(app, "App", f));
  execFileSync("ruby", ["-e", `
require 'xcodeproj'
project = Xcodeproj::Project.open(ARGV[0])
target = project.targets.find { |t| t.name == 'App' }
group = project.main_group.find_subpath('App', false)
ARGV[1..].each do |f|
  next if group.files.any? { |r| r.path == f }
  target.add_file_references([group.new_reference(f)])
end
project.save
`, join(app, "App.xcodeproj"), ...SOURCES], { stdio: "inherit" });
  // the storyboard starts our view controller, which registers the plugin
  patch(join(app, "App", "Base.lproj", "Main.storyboard"), (s) =>
    s.replace('customClass="CAPBridgeViewController" customModule="Capacitor"', 'customClass="NyxViewController" customModule="App" customModuleProvider="target"'));
  patch(join(app, "Podfile"), (s) => s.replace("  # Add your Pods here", `  # Add your Pods here\n  pod 'onnxruntime-objc', '${ORT}'`));
}

// minimum iOS and version numbers
patch(join(app, "Podfile"), (s) => s.replace(/platform :ios, '[^']+'/, `platform :ios, '${MIN_IOS}'`));
const [maj, min, pat] = version.split(".").map(Number);
patch(join(app, "App.xcodeproj", "project.pbxproj"), (s) => s
  .replace(/IPHONEOS_DEPLOYMENT_TARGET = [^;]+;/g, `IPHONEOS_DEPLOYMENT_TARGET = ${MIN_IOS};`)
  .replace(/MARKETING_VERSION = [^;]+;/g, `MARKETING_VERSION = ${version};`)
  .replace(/CURRENT_PROJECT_VERSION = [^;]+;/g, `CURRENT_PROJECT_VERSION = ${maj * 10000 + min * 100 + pat};`));

// saved files (Documents/Nyxora) show up in the Files app
patch(join(app, "App", "Info.plist"), (s) => s.replace(/<\/dict>\s*<\/plist>\s*$/, `\t<key>UIFileSharingEnabled</key>\n\t<true/>\n\t<key>LSSupportsOpeningDocumentsInPlace</key>\n\t<true/>\n</dict>\n</plist>\n`));
console.log(`iOS project ready: Nyxora ${version}, iOS ${MIN_IOS}+, ${NATIVE ? `native engine (onnxruntime-objc ${ORT})` : "onnxruntime-web engine"}`);
