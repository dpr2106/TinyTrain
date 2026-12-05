import { join } from 'node:path'

import { app, BrowserWindow, ipcMain } from 'electron'

import { EngineClient } from './engine'

let mainWindow: BrowserWindow | null = null
const engine = new EngineClient()

function createWindow(): void {
  mainWindow = new BrowserWindow({
    width: 1100,
    height: 780,
    minWidth: 820,
    minHeight: 600,
    show: false,
    backgroundColor: '#0f172a',
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  })

  mainWindow.on('ready-to-show', () => mainWindow?.show())

  const devUrl = process.env['ELECTRON_RENDERER_URL']
  if (devUrl) {
    void mainWindow.loadURL(devUrl)
  } else {
    void mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

app.whenReady().then(() => {
  engine.on('event', (event: unknown) => mainWindow?.webContents.send('engine:event', event))
  engine.on('status', (status: unknown) => mainWindow?.webContents.send('engine:status', status))

  ipcMain.handle('engine:handshake', () => engine.handshake())
  ipcMain.handle('engine:trainDemo', () => engine.trainDemo())

  createWindow()
  void engine.start()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow()
    }
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})

app.on('before-quit', () => engine.stop())
