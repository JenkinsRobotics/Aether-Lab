const { app, BrowserWindow, dialog, shell } = require('electron');
const path = require('node:path');
const fs = require('node:fs/promises');
const { startServer } = require('./server.cjs');

let runtime;
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on('web-contents-created', (_event, contents) => {
    contents.setWindowOpenHandler(({ url }) => { if (/^https:\/\//.test(url)) void shell.openExternal(url); return { action: 'deny' }; });
    contents.on('will-navigate', (event, url) => { if (new URL(url).origin !== runtime?.origin) { event.preventDefault(); if (/^https:\/\//.test(url)) void shell.openExternal(url); } });
  });
  app.on('second-instance', () => { const win = BrowserWindow.getAllWindows()[0]; if (win) { win.restore(); win.focus(); } });
  app.whenReady().then(async () => {
    const resources = app.isPackaged ? process.resourcesPath : path.resolve(__dirname, '..');
    // A stable address keeps what the app remembers in the browser's storage (progress, windows) between launches.
    const settingsFile = path.join(app.getPath('userData'), 'runtime-port.json');
    let port = 0;
    try { port = JSON.parse(await fs.readFile(settingsFile, 'utf8')).port; } catch {}
    const workspaceDir = process.env.AETHER_STUDENT_WORKSPACE || path.join(app.getPath('documents'), 'Aether Lab Workspace');
    runtime = await startServer({ root: path.join(resources, 'dist'), port, workspaceDir });
    await fs.mkdir(app.getPath('userData'), { recursive: true });
    await fs.writeFile(settingsFile, JSON.stringify({ port: Number(new URL(runtime.origin).port) }));
    const win = new BrowserWindow({ width: 1440, height: 960, minWidth: 900, minHeight: 600, title: 'Aether Lab', webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false } });
    await win.loadURL(runtime.origin + '/');
  }).catch(error => { dialog.showErrorBox('Aether Lab could not start', error.message); app.quit(); });
  app.on('window-all-closed', () => app.quit());
  app.on('before-quit', () => runtime?.close());
}
