// Bridges the UI to the desktop shell: real file paths for drag and drop, folder picker, reveal in Explorer, updates.
const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("nyxoraShell", {
  platform: process.platform,
  pathFor: (file) => {
    try { return webUtils.getPathForFile(file) || null; } catch { return null; }
  },
  pickFolder: (current) => ipcRenderer.invoke("pick-folder", current),
  reveal: (p) => ipcRenderer.invoke("reveal", p),
  updateStatus: () => ipcRenderer.invoke("update-status"),
  checkUpdate: () => ipcRenderer.invoke("update-check"),
  installUpdate: () => ipcRenderer.invoke("update-install"),
  onUpdate: (fn) => ipcRenderer.on("update-state", (_e, s) => fn(s)),
});
