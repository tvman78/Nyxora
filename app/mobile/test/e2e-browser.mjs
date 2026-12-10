// End-to-end test of the mobile bundle in headless Edge/Chrome at phone size, through the same API the UI uses.
// Build first with: node build.mjs --wasm --model <Kim_Vocal_2.onnx>
// Usage: node test/e2e-browser.mjs <browser.exe> <clip.wav> <screenshot dir>
import { spawn } from "node:child_process";
import { createReadStream, existsSync, mkdtempSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [browser, clip, shots] = process.argv.slice(2);
const www = join(dirname(fileURLToPath(import.meta.url)), "..", "www");
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".wasm": "application/wasm", ".wav": "audio/wav", ".onnx": "application/octet-stream" };
const server = createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  const file = url === "/test/clip.wav" ? clip : join(www, url === "/" ? "index.html" : url);
  if (!existsSync(file) || statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": types[extname(file)] || "application/octet-stream", "content-length": statSync(file).size });
  if (req.method === "HEAD") return res.end();
  createReadStream(file).pipe(res);
}).listen(0);
const port = server.address().port;

const profile = mkdtempSync(join(tmpdir(), "nyx-e2e-"));
const proc = spawn(browser, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--lang=tr", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((resolve) => proc.stderr.on("data", (d) => { const m = String(d).match(/ws:\/\/\S+/); if (m) resolve(m[0]); }));
const browserWs = new WebSocket(wsUrl);
await new Promise((r) => (browserWs.onopen = r));
let seq = 0;
const pending = new Map();
browserWs.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } else if (m.method === "Runtime.consoleAPICalled") console.log("  [page]", m.params.args.map((a) => a.value).join(" ")); };
const send = (method, params = {}, sessionId) => new Promise((resolve) => { const id = ++seq; pending.set(id, resolve); browserWs.send(JSON.stringify({ id, method, params, sessionId })); });
const { result: { targetId } } = await send("Target.createTarget", { url: "about:blank" });
const { result: { sessionId } } = await send("Target.attachToTarget", { targetId, flatten: true });
const page = (m, p) => send(m, p, sessionId);
// In a browser the phone engine saves outputs as downloads; a test must never put files in the user's Downloads folder.
// ("deny" is not enough: Edge still leaves a partial .tmp file in Downloads.)
await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: mkdtempSync(join(tmpdir(), "nyx-dl-")) });
// The bundle saves outputs in a plain browser with an <a download> click. Swallow those clicks so no file is written at all.
await page("Page.addScriptToEvaluateOnNewDocument", { source: "(() => { const c = HTMLAnchorElement.prototype.click; HTMLAnchorElement.prototype.click = function () { if (this.hasAttribute('download')) { (window.__downloads ||= []).push(this.download); return; } return c.call(this); }; })()" });
await page("Runtime.enable");
await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
await page("Page.navigate", { url: `http://127.0.0.1:${port}/?lang=tr` });
const evaluate = async (expr) => {
  const r = await page("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text);
  return r.result.result.value;
};
const shot = async (name) => {
  const r = await page("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
  writeFileSync(join(shots, name), Buffer.from(r.result.data, "base64"));
};
await new Promise((r) => setTimeout(r, 2500));

const results = await evaluate(`(async () => {
  const api = window.NyxLocal.request, out = {};
  const file = new File([await (await fetch('/test/clip.wav')).blob()], 'clip.wav', { type: 'audio/wav' });
  const fd = new FormData(); fd.append('file', file, 'clip.wav');
  const up = await api('/api/upload', { method: 'POST', body: fd });
  out.probe = await api('/api/probe', { method: 'POST', body: { source: up.path } });
  out.info = (await api('/api/info')).models.map((m) => m.id + ':' + m.available).join(' ');
  const events = [];
  window.NyxLocal.subscribe((ev) => ev.job && events.push(ev.job));
  const runJob = async (settings, preset) => {
    const { jobs: [j] } = await api('/api/jobs', { method: 'POST', body: { sources: [up.path], settings, preset } });
    for (let i = 0; i < 1200; i++) {
      const cur = (await api('/api/jobs')).jobs.find((x) => x.id === j.id);
      if (['done', 'failed', 'cancelled'].includes(cur.state)) return { state: cur.state, error: cur.error, model: cur.result?.model, seconds: cur.result?.seconds, outputs: cur.result?.outputs.map((o) => o.stem + '=' + (o.path || 'skipped')), notes: cur.result?.notes };
      await new Promise((r) => setTimeout(r, 500));
    }
    return { state: 'timeout' };
  };
  const base = (await api('/api/info')).defaults;
  out.builtin = await runJob({ ...base, model: 'builtin', export: { ...base.export, format: 'flac', bit_depth: '24' } }, 'custom');
  out.slowed = await runJob(null, 'slowed-reverb');
  out.mdx = await runJob({ ...base, mode: 'fast' }, 'custom');
  out.preview = await api('/api/preview', { method: 'POST', body: { source: up.path, start: 0, end: 4, settings: { ...base, mode: 'fast' }, preset: 'custom' } }).then((r) => ({ model: r.model, stems: Object.keys(r.urls), notes: r.notes }));
  out.progressEvents = events.length;
  out.logs = (await api('/api/logs')).split('\\n').slice(0, 4);
  return out;
})()`);
console.log(JSON.stringify(results, null, 2));
await evaluate("window.scrollTo(0, 0)");
await shot("mobile-top.png");
await evaluate("document.querySelector('.queue').scrollIntoView()");
await shot("mobile-queue.png");
const ok = results.builtin.state === "done" && results.slowed.state === "done" && results.mdx.state === "done" && results.mdx.model === "mdx-kim2";
console.log(ok ? "E2E OK" : "E2E FAILED");
browserWs.close(); proc.kill(); server.close();
process.exit(ok ? 0 : 1);
