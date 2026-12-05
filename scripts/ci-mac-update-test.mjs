// CI check of the macOS in-app update on a real DMG: installs the app into a temporary Applications folder, stages a
// copy from the DMG exactly as app/desktop/updater.cjs does, runs the swap script while a stand-in process "is"
// Nyxora, and checks the swapped app is the new one, intact (codesign) and that the old copy is gone.
// Usage: node scripts/ci-mac-update-test.mjs <Nyxora-x.y.z-mac-ARCH.dmg>
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

const dmg = process.argv[2];
process.env.NYXORA_NO_REOPEN = "1"; // do not launch the app on the CI machine
const { script } = createRequire(import.meta.url)("../app/desktop/mac-install.cjs");
const run = (cmd, args) => execFileSync(cmd, args, { encoding: "utf8" });
const root = mkdtempSync(join(tmpdir(), "nyx-update-"));
const apps = join(root, "Applications"), mnt = join(root, "mnt"), stage = join(root, "stage");
mkdirSync(apps); mkdirSync(mnt); mkdirSync(stage);

const fromDmg = (target) => {
  run("/usr/bin/hdiutil", ["attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", mnt, dmg]);
  try {
    const name = readdirSync(mnt).find((f) => f.endsWith(".app"));
    if (!name) throw new Error("no app inside the DMG");
    run("/usr/bin/ditto", [join(mnt, name), target]);
  } finally { run("/usr/bin/hdiutil", ["detach", mnt, "-force"]); }
};

const installed = join(apps, "Nyxora.app"), staged = join(stage, "Nyxora.app");
fromDmg(installed);
writeFileSync(join(installed, "Contents", "OLD-VERSION-MARKER"), "old");
fromDmg(staged);
run("/usr/bin/codesign", ["--verify", "--deep", staged]);
console.log("staged copy verified");

const sh = join(root, "install.sh");
writeFileSync(sh, script, { mode: 0o755 });
// A detached `sleep 3` stands in for the running app (detached so it is reaped by launchd, not left as our zombie).
const fakePid = run("/bin/bash", ["-c", "sleep 3 >/dev/null 2>&1 & echo $!"]).trim();
const t0 = Date.now();
run("/bin/bash", [sh, fakePid, installed, staged]);
const waited = (Date.now() - t0) / 1000;

const checks = {
  "waited for the app to quit": waited >= 2,
  "new app in place": existsSync(join(installed, "Contents", "MacOS")),
  "old copy replaced": !existsSync(join(installed, "Contents", "OLD-VERSION-MARKER")),
  "no leftovers": !existsSync(`${installed}.old`) && !existsSync(staged),
};
run("/usr/bin/codesign", ["--verify", "--deep", installed]);
checks["signature intact after swap"] = true;
for (const [k, v] of Object.entries(checks)) console.log(`${v ? "ok  " : "FAIL"} ${k}`);
if (!Object.values(checks).every(Boolean)) process.exit(1);
console.log(`MAC UPDATE OK (swap waited ${waited.toFixed(1)} s)`);
