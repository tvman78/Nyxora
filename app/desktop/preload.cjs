// Exposes real file paths for dropped files so the engine reads them in place (no upload copy).
const { contextBridge, webUtils } = require("electron");

contextBridge.exposeInMainWorld("nyxoraShell", {
  pathFor: (file) => {
    try { return webUtils.getPathForFile(file) || null; } catch { return null; }
  },
  platform: process.platform,
});
