// Nyxora desktop shell (Windows 10/11, macOS): starts the bundled engine and shows the UI.
const { app, BrowserWindow, shell } = require("electron");
const { spawn } = require("node:child_process");
const crypto = require("node:crypto");
const net = require("node:net");
const path = require("node:path");

let engine = null;
let win = null;
const token = crypto.randomBytes(24).toString("base64url");

function freePort() {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => { const { port } = srv.address(); srv.close(() => resolve(port)); });
  });
}

function engineCommand(port) {
  // Packaged: PyInstaller build in resources/engine. Development: the project venv.
  const packaged = path.join(process.resourcesPath || "", "engine", process.platform === "win32" ? "nyxora-engine.exe" : "nyxora-engine");
  if (app.isPackaged) return { cmd: packaged, args: ["serve", "--port", String(port)] };
  const root = path.resolve(__dirname, "..", "..");
  const py = process.platform === "win32" ? path.join(root, ".venv", "Scripts", "python.exe") : path.join(root, ".venv", "bin", "python");
  return { cmd: py, args: ["-m", "nyxora", "serve", "--port", String(port)] };
}

async function startEngine() {
  const port = await freePort();
  const { cmd, args } = engineCommand(port);
  const env = { ...process.env, NYXORA_TOKEN: token };
  if (app.isPackaged) env.NYXORA_WEB = path.join(process.resourcesPath, "web");
  engine = spawn(cmd, args, { env, windowsHide: true });
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("engine did not start")), 30000);
    engine.stdout.on("data", (d) => {
      if (String(d).includes("NYXORA_READY")) { clearTimeout(timer); resolve(`http://127.0.0.1:${port}/`); }
    });
    engine.on("exit", (code) => { clearTimeout(timer); reject(new Error(`engine exited (${code})`)); });
  });
}

async function createWindow() {
  win = new BrowserWindow({
    width: 1480, height: 940, minWidth: 980, minHeight: 640, backgroundColor: "#090a0f",
    title: "Nyxora", icon: path.join(__dirname, "..", "..", "assets", "icon", "nyxora-1024.png"),
    webPreferences: { preload: path.join(__dirname, "preload.cjs"), contextIsolation: true, sandbox: true },
  });
  win.setMenuBarVisibility(false);
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, url) => { if (!url.startsWith("http://127.0.0.1:")) e.preventDefault(); });
  try {
    await win.loadURL(await startEngine());
  } catch (err) {
    await win.loadURL(`data:text/html,<body style="background:#090a0f;color:#ff5c7a;font-family:sans-serif;padding:40px">Nyxora engine failed to start: ${encodeURIComponent(err.message)}</body>`);
  }
}

app.whenReady().then(createWindow);
app.on("window-all-closed", () => app.quit());
app.on("before-quit", () => { if (engine && !engine.killed) engine.kill(); });
