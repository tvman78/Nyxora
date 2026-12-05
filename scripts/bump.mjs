// Bumps the patch version (or sets the one given) in every place that carries it; prints the new version.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const pkgPath = join(root, "app", "desktop", "package.json");
const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
let next = process.argv[2];
if (!next) {
  const [a, b, c] = pkg.version.split(".").map(Number);
  next = `${a}.${b}.${c + 1}`;
}
if (!/^\d+\.\d+\.\d+$/.test(next)) throw new Error(`bad version: ${next}`);

pkg.version = next;
writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + "\n");
const mobilePath = join(root, "app", "mobile", "package.json");
const mobile = JSON.parse(readFileSync(mobilePath, "utf8"));
mobile.version = next;
writeFileSync(mobilePath, JSON.stringify(mobile, null, 2) + "\n");
const edits = [
  [join(root, "engine", "nyxora", "__init__.py"), /__version__ = "[^"]+"/, `__version__ = "${next}"`],
  [join(root, "engine", "pyproject.toml"), /^version = "[^"]+"/m, `version = "${next}"`],
];
for (const [file, re, value] of edits) {
  writeFileSync(file, readFileSync(file, "utf8").replace(re, value));
}
process.stdout.write(next);
