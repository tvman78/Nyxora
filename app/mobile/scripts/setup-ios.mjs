// Prepares the generated Capacitor iOS project (after `npx cap add ios --packagemanager CocoaPods`), on a Mac:
// adds the native NyxEngine plugin and onnxruntime, version numbers and Files-app access to saved results.
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = join(dirname(fileURLToPath(import.meta.url)), "..");
const app = join(here, "ios", "App");
if (!existsSync(app)) throw new Error("run `npx cap add ios --packagemanager CocoaPods` first");
const version = JSON.parse(readFileSync(join(here, "package.json"), "utf8")).version;
const ORT = "1.30.0";
const SOURCES = ["Fft.swift", "MdxCore.swift", "NyxEnginePlugin.swift", "NyxViewController.swift"];

const patch = (file, edit) => {
  const before = readFileSync(file, "utf8"), after = edit(before);
  if (after === before) throw new Error(`could not patch ${file}`);
  writeFileSync(file, after);
};

// 1. plugin sources, added to the App target with the xcodeproj gem (ships with CocoaPods)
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

// 2. the storyboard starts our view controller, which registers the plugin
patch(join(app, "App", "Base.lproj", "Main.storyboard"), (s) =>
  s.replace('customClass="CAPBridgeViewController" customModule="Capacitor"', 'customClass="NyxViewController" customModule="App" customModuleProvider="target"'));

// 3. onnxruntime (needs iOS 15.1+)
patch(join(app, "Podfile"), (s) => s
  .replace(/platform :ios, '[^']+'/, "platform :ios, '15.1'")
  .replace("  # Add your Pods here", `  # Add your Pods here\n  pod 'onnxruntime-objc', '${ORT}'`));

// 4. minimum iOS and version numbers
const [maj, min, pat] = version.split(".").map(Number);
patch(join(app, "App.xcodeproj", "project.pbxproj"), (s) => s
  .replace(/IPHONEOS_DEPLOYMENT_TARGET = [^;]+;/g, "IPHONEOS_DEPLOYMENT_TARGET = 15.1;")
  .replace(/MARKETING_VERSION = [^;]+;/g, `MARKETING_VERSION = ${version};`)
  .replace(/CURRENT_PROJECT_VERSION = [^;]+;/g, `CURRENT_PROJECT_VERSION = ${maj * 10000 + min * 100 + pat};`));

// 5. saved files (Documents/Nyxora) show up in the Files app
patch(join(app, "App", "Info.plist"), (s) => s.replace(/<\/dict>\s*<\/plist>\s*$/, `\t<key>UIFileSharingEnabled</key>\n\t<true/>\n\t<key>LSSupportsOpeningDocumentsInPlace</key>\n\t<true/>\n</dict>\n</plist>\n`));
console.log(`iOS project ready: Nyxora ${version}, onnxruntime-objc ${ORT}`);
