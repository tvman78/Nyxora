'use strict';
/* Nyxora in-app updates via GitHub Releases | Made by Tv Man
   Checks at startup, every 4 hours and when the user presses "Check for updates"; downloads in the background and
   installs on "Restart now".
   Windows: electron-updater (NSIS installer, also installs when the app quits).
   macOS: the app is only ad-hoc signed, so Squirrel.Mac cannot be used. Nyxora downloads the DMG for this Mac
   (Apple silicon or Intel), checks its size and SHA-256, copies the new app out of it, and on restart a small script
   swaps it in place of the running app and opens it. If the app folder is not writable (or the app runs from the
   DMG), it falls back to opening the DMG download. */
const { app, ipcMain, net, shell } = require('electron');
const { execFile, spawn } = require('child_process');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const LATEST = 'https://api.github.com/repos/tvman78/Nyxora/releases/latest';
let state = { state: 'idle', version: null, percent: 0, error: '', notes: '' };
let getWin = () => null;
let updater = null; // electron-updater (Windows)
let macEnabled = false;

const status = () => ({ ...state, current: app.getVersion(), enabled: !!updater || macEnabled, action: 'restart' });
function set(patch) {
  state = { ...state, ...patch };
  const win = getWin();
  if (win && !win.isDestroyed()) win.webContents.send('update-state', status());
}

function errorCode(err) {
  const message = String((err && err.message) || err);
  if (/ENOTFOUND|ECONNREFUSED|ETIMEDOUT|ECONNRESET|net::ERR|fetch failed/i.test(message)) return 'network';
  if (/404|No published versions|Cannot find latest/i.test(message)) return 'norelease';
  if (/sha512 checksum mismatch|sha256|size/i.test(message)) return 'corrupt';
  return 'other';
}

function notesText(notes) {
  const text = Array.isArray(notes) ? notes.map((n) => (n && n.note) || '').join('\n') : String(notes || '');
  return text.replace(/<li[^>]*>/gi, '\n• ').replace(/<br\s*\/?>|<\/p>|<\/h\d>/gi, '\n').replace(/<[^>]+>/g, '')
    .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .split('\n').map((line) => line.trim()).filter(Boolean).slice(0, 30).join('\n');
}

const newer = (a, b) => {
  const pa = String(a).split('.').map(Number), pb = String(b).split('.').map(Number);
  for (let i = 0; i < 3; i++) if ((pa[i] || 0) !== (pb[i] || 0)) return (pa[i] || 0) > (pb[i] || 0);
  return false;
};

// ------------------------------------------------------------------ macOS
const run = (cmd, args) => new Promise((resolve, reject) =>
  execFile(cmd, args, { maxBuffer: 1 << 20 }, (err, stdout, stderr) => (err ? reject(new Error(`${path.basename(cmd)}: ${stderr || err.message}`)) : resolve(stdout))));
const bundlePath = () => path.resolve(process.execPath, '..', '..', '..'); // .../Nyxora.app/Contents/MacOS/Nyxora
const workDir = () => path.join(app.getPath('temp'), 'nyxora-update');
let manualUrl = '';
let staged = null; // { app: path to the new Nyxora.app, version }

function canReplaceApp() {
  const bundle = bundlePath();
  if (!bundle.endsWith('.app') || bundle.startsWith('/Volumes/')) return false;
  try { fs.accessSync(path.dirname(bundle), fs.constants.W_OK); fs.accessSync(bundle, fs.constants.W_OK); return true; } catch { return false; }
}

async function download(asset, file) {
  const res = await net.fetch(asset.browser_download_url, { headers: { 'User-Agent': 'Nyxora-app' } });
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  const total = asset.size || Number(res.headers.get('content-length')) || 0;
  const out = fs.createWriteStream(file);
  const hash = crypto.createHash('sha256');
  let got = 0, last = 0;
  const reader = res.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      hash.update(chunk);
      got += chunk.length;
      if (!out.write(chunk)) await new Promise((r) => out.once('drain', r));
      if (Date.now() - last > 300 && total) { last = Date.now(); set({ percent: Math.min(99, Math.floor((got * 100) / total)) }); }
    }
  } finally {
    await new Promise((r) => out.end(r));
  }
  if (asset.size && got !== asset.size) throw new Error(`size mismatch (${got} of ${asset.size} bytes)`);
  const digest = String(asset.digest || '');
  if (digest.startsWith('sha256:') && digest.slice(7) !== hash.digest('hex')) throw new Error('sha256 mismatch');
}

async function stageFromDmg(dmg, version) {
  const dir = workDir(), mnt = path.join(dir, 'mnt'), target = path.join(dir, 'Nyxora.app');
  fs.mkdirSync(mnt, { recursive: true });
  await run('/usr/bin/hdiutil', ['attach', '-nobrowse', '-readonly', '-noautoopen', '-mountpoint', mnt, dmg]);
  try {
    const name = fs.readdirSync(mnt).find((f) => f.endsWith('.app'));
    if (!name) throw new Error('no app inside the DMG');
    await run('/usr/bin/ditto', [path.join(mnt, name), target]);
  } finally {
    await run('/usr/bin/hdiutil', ['detach', mnt, '-force']).catch(() => {});
  }
  await run('/usr/bin/codesign', ['--verify', '--deep', target]); // intact copy of the ad-hoc signed app
  fs.rmSync(dmg, { force: true });
  staged = { app: target, version };
}

let macBusy = false;
async function checkMac() {
  if (macBusy) return;
  if (state.state === 'downloaded' && staged) { set({}); return; }
  macBusy = true;
  set({ state: 'checking', error: '' });
  try {
    const res = await net.fetch(LATEST, { headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'Nyxora-app' } });
    if (!res.ok) throw new Error(res.status === 404 ? '404' : `net::ERR HTTP ${res.status}`);
    const rel = await res.json();
    const version = String(rel.tag_name || '').replace(/^v/, '');
    const dmg = (rel.assets || []).find((a) => a.name.endsWith(`-mac-${process.arch}.dmg`));
    if (!dmg || !newer(version, app.getVersion())) { set({ state: 'none' }); return; }
    const notes = notesText(rel.body);
    if (!/^https:\/\/github\.com\//.test(dmg.browser_download_url)) throw new Error('unexpected download host');
    if (!canReplaceApp()) { manualUrl = dmg.browser_download_url; set({ state: 'manual', version, notes }); return; }
    set({ state: 'downloading', version, percent: 0, notes });
    const dir = workDir();
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, dmg.name);
    await download(dmg, file);
    await stageFromDmg(file, version);
    set({ state: 'downloaded', version, percent: 100 });
  } catch (err) {
    set({ state: 'error', error: errorCode(err), detail: String(err.message || err).slice(0, 300) });
  } finally {
    macBusy = false;
  }
}

function installMac() {
  if (!staged || !fs.existsSync(staged.app)) return false;
  const script = path.join(workDir(), 'install.sh');
  fs.writeFileSync(script, require('./mac-install.cjs').script, { mode: 0o755 });
  spawn('/bin/bash', [script, String(process.pid), bundlePath(), staged.app], { detached: true, stdio: 'ignore' }).unref();
  setImmediate(() => app.quit());
  return true;
}

// ------------------------------------------------------------------ setup
function setup() {
  if (process.platform === 'darwin' && app.isPackaged) {
    macEnabled = true;
    setTimeout(checkMac, 8000);
    setInterval(checkMac, 4 * 60 * 60 * 1000).unref();
    return;
  }
  if (process.platform !== 'win32' || !app.isPackaged) return;
  if (!fs.existsSync(path.join(process.resourcesPath, 'app-update.yml'))) return;
  ({ autoUpdater: updater } = require('electron-updater'));
  updater.autoDownload = true;
  updater.autoInstallOnAppQuit = true;
  updater.allowPrerelease = false;
  updater.logger = null;
  updater.on('checking-for-update', () => { if (state.state !== 'downloading' && state.state !== 'downloaded') set({ state: 'checking', error: '' }); });
  updater.on('update-available', (info) => set({ state: 'downloading', version: info.version, percent: 0 }));
  updater.on('update-not-available', () => set({ state: 'none' }));
  updater.on('download-progress', (p) => set({ state: 'downloading', percent: Math.round(p.percent || 0) }));
  updater.on('update-downloaded', (info) => set({ state: 'downloaded', version: info.version, percent: 100, notes: notesText(info.releaseNotes) }));
  updater.on('error', (err) => set({ state: 'error', error: errorCode(err) }));
  const check = () => updater.checkForUpdates().catch(() => {});
  setTimeout(check, 8000);
  setInterval(check, 4 * 60 * 60 * 1000).unref();
}

function registerUpdater(winGetter) {
  getWin = winGetter;
  setup();
  ipcMain.handle('update-status', () => status());
  ipcMain.handle('update-check', async () => {
    if (macEnabled) { await checkMac(); return { ok: state.state !== 'error' }; }
    if (!updater) { set({ state: 'error', error: 'unsupported' }); return { ok: false }; }
    if (state.state === 'downloading' || state.state === 'downloaded') { set({}); return { ok: true }; }
    try { await updater.checkForUpdates(); return { ok: true }; } catch (err) { set({ state: 'error', error: errorCode(err) }); return { ok: false }; }
  });
  ipcMain.handle('update-install', () => {
    if (state.state === 'manual' && /^https:\/\/github\.com\//.test(manualUrl)) { shell.openExternal(manualUrl); return { ok: true }; }
    if (state.state !== 'downloaded') return { ok: false };
    if (macEnabled) {
      if (installMac()) return { ok: true };
      set({ state: 'error', error: 'install' });
      return { ok: false };
    }
    if (!updater) return { ok: false };
    setImmediate(() => updater.quitAndInstall(true, true));
    return { ok: true };
  });
}

module.exports = { registerUpdater };
