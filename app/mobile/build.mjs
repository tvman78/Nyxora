// Assembles the mobile web bundle in www/: the desktop UI (app/web) plus the on-device engine.
//   node build.mjs                 Android/iOS build (models run natively through the NyxEngine plugin)
//   node build.mjs --wasm          also bundle onnxruntime-web, for running in a desktop browser
//   node build.mjs --wasm --model <Kim_Vocal_2.onnx>   copy a model for local browser tests (never committed)
import { build } from "esbuild";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const web = join(here, "..", "web"), www = join(here, "www"), local = join(www, "local");
const args = process.argv.slice(2);
const withWasm = args.includes("--wasm");
const modelArg = args.includes("--model") ? args[args.indexOf("--model") + 1] : null;
const version = JSON.parse(readFileSync(join(here, "..", "desktop", "package.json"), "utf8")).version;

rmSync(www, { recursive: true, force: true });
mkdirSync(local, { recursive: true });
cpSync(web, www, { recursive: true });

let html = readFileSync(join(www, "index.html"), "utf8")
  .replace("__NYXORA_TOKEN__", "on-device")
  .replace('<script src="i18n.js"></script>', '<script src="local/nyx-local.js"></script>\n<script src="i18n.js"></script>');
writeFileSync(join(www, "index.html"), html);

const common = { bundle: true, minify: true, sourcemap: false, target: ["chrome100", "safari16"], define: { __NYX_VERSION__: JSON.stringify(version) }, logLevel: "warning" };
await build({ ...common, entryPoints: [join(here, "src", "local-api.js")], outfile: join(local, "nyx-local.js"), format: "iife" });
await build({ ...common, entryPoints: [join(here, "src", "worker.js")], outfile: join(local, "worker.js"), format: "esm", plugins: withWasm ? [] : [stubOrt()] });

if (withWasm) {
  const dist = join(here, "node_modules", "onnxruntime-web", "dist");
  for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) cpSync(join(dist, f), join(local, f));
}
if (modelArg) {
  mkdirSync(join(www, "models"), { recursive: true });
  cpSync(modelArg, join(www, "models", "Kim_Vocal_2.onnx"));
}
console.log(`www built: Nyxora ${version}${withWasm ? " + onnxruntime-web" : ""}${modelArg ? " + local model" : ""}`);

// Native builds never use the in-browser runtime: replace it with a stub so the app stays small.
function stubOrt() {
  return {
    name: "stub-ort",
    setup(b) {
      b.onResolve({ filter: /^onnxruntime-web\/wasm$/ }, () => ({ path: "ort-stub", namespace: "stub" }));
      b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({ contents: "export const env = { wasm: {} }; export const InferenceSession = { create() { throw new Error('in-browser models are not bundled in this build'); } }; export class Tensor {}", loader: "js" }));
    },
  };
}
