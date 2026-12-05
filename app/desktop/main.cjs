// Nyxora desktop shell (Windows 10/11, macOS): starts the bundled engine and shows the UI.
const { app, BrowserWindow, dialog, ipcMain, shell } = require("electron");
const { spawn } = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");
const { registerUpdater } = require("./updater.cjs");

let engine = null;
let win = null;
const token = crypto.randomBytes(24).toString("base64url");

if (!app.requestSingleInstanceLock()) app.quit();
app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });

function freePort() {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => { const { port } = srv.address(); srv.close(() => resolve(port)); });
  });
}

function engineCommand(port) {
  const args = ["-m", "nyxora", "serve", "--port", String(port)];
  if (app.isPackaged) {
    // Embedded CPython in resources/runtime; -I keeps it isolated from any Python the user has installed.
    const exe = path.join(process.resourcesPath, "runtime", process.platform === "win32" ? "python.exe" : "bin/python3");
    return { cmd: exe, args: ["-I", ...args] };
  }
  const root = path.resolve(__dirname, "..", "..");
  const py = process.platform === "win32" ? path.join(root, ".venv", "Scripts", "python.exe") : path.join(root, ".venv", "bin", "python");
  return { cmd: py, args };
}

async function startEngine() {
  const port = await freePort();
  const { cmd, args } = engineCommand(port);
  const env = { ...process.env, NYXORA_TOKEN: token, PYTHONNOUSERSITE: "1", PYTHONUTF8: "1" };
  delete env.PYTHONPATH;
  delete env.PYTHONHOME;
  if (app.isPackaged) {
    env.NYXORA_WEB = path.join(process.resourcesPath, "web");
    // Never write .pyc files inside the (signed) app bundle; the runtime ships pre-compiled.
    if (process.platform === "darwin") env.PYTHONDONTWRITEBYTECODE = "1";
  }
  engine = spawn(cmd, args, { env, windowsHide: true });
  const logFile = path.join(app.getPath("userData"), "engine-start.log");
  const log = fs.createWriteStream(logFile, { flags: "w" });
  engine.stderr.pipe(log);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`engine did not start in time (see ${logFile})`)), 60000);
    engine.stdout.on("data", (d) => {
      log.write(d);
      if (String(d).includes("NYXORA_READY")) { clearTimeout(timer); resolve(`http://127.0.0.1:${port}/`); }
    });
    engine.on("exit", (code) => { clearTimeout(timer); reject(new Error(`engine exited with code ${code} (see ${logFile})`)); });
  });
}

function registerShellApi() {
  ipcMain.handle("pick-folder", async (_e, current) => {
    const r = await dialog.showOpenDialog(win, { defaultPath: current || undefined, properties: ["openDirectory", "createDirectory"] });
    return r.canceled ? null : r.filePaths[0];
  });
  ipcMain.handle("reveal", (_e, p) => {
    if (typeof p === "string" && fs.existsSync(p)) shell.showItemInFolder(p);
  });
}

async function createWindow() {
  win = new BrowserWindow({
    width: 1480, height: 940, minWidth: 980, minHeight: 640, backgroundColor: "#090a0f", show: false,
    title: "Nyxora", icon: path.join(__dirname, "icon.png"),
    webPreferences: { preload: path.join(__dirname, "preload.cjs"), contextIsolation: true, sandbox: true },
  });
  win.setMenuBarVisibility(false);
  win.once("ready-to-show", () => win.show());
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https:\/\//.test(url)) shell.openExternal(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, url) => { if (!url.startsWith("http://127.0.0.1:")) e.preventDefault(); });
  await win.loadURL(`data:text/html;charset=utf-8,<body style="background:%23090a0f;color:%238a90a8;font-family:Segoe UI,-apple-system,sans-serif;display:grid;place-items:center;height:95vh">Starting Nyxora</body>`);
  try {
    await win.loadURL(await startEngine());
  } catch (err) {
    await win.loadURL(`data:text/html;charset=utf-8,<body style="background:%23090a0f;color:%23ff5c7a;font-family:Segoe UI,sans-serif;padding:40px">Nyxora engine failed to start.<br><br>${encodeURIComponent(err.message)}</body>`);
  }
}

app.whenReady().then(() => {
  registerShellApi();
  registerUpdater(() => win);
  createWindow();
});
app.on("window-all-closed", () => app.quit());
app.on("before-quit", () => { if (engine && engine.exitCode === null) engine.kill(); });
