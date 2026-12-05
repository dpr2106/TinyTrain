import { join } from 'node:path'

import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

import type {
  DirectoryChoice,
  EngineErrorInfo,
  TrainOptions,
  TrainResponse
} from '../shared/types'
import { EngineClient, type EngineError } from './engine'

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

function normalizeOptions(value: unknown): TrainOptions {
  const input = value && typeof value === 'object' ? (value as Partial<TrainOptions>) : {}
  const task =
    input.task === 'classification' || input.task === 'regression' ? input.task : 'auto'
  const options: TrainOptions = {
    model: typeof input.model === 'string' && input.model ? input.model : 'logistic_regression',
    task
  }
  if (typeof input.exportDir === 'string' && input.exportDir) {
    options.exportDir = input.exportDir
  }
  return options
}

function describeError(error: unknown): EngineErrorInfo {
  if (error instanceof Error) {
    const engineError = error as EngineError
    const info: EngineErrorInfo = { message: error.message }
    if (typeof engineError.code === 'number') {
      info.code = engineError.code
    }
    if (typeof engineError.kind === 'string') {
      info.kind = engineError.kind
    }
    return info
  }
  return { message: String(error) }
}

app.whenReady().then(() => {
  engine.on('event', (event: unknown) => mainWindow?.webContents.send('engine:event', event))
  engine.on('status', (status: unknown) => mainWindow?.webContents.send('engine:status', status))

  ipcMain.handle('engine:handshake', () => engine.handshake())

  ipcMain.handle('engine:train', async (_event, value: unknown): Promise<TrainResponse> => {
    try {
      return { ok: true, result: await engine.train(normalizeOptions(value)) }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle('engine:cancel', () => engine.cancel())

  ipcMain.handle('dialog:chooseDirectory', async (): Promise<DirectoryChoice> => {
    if (!mainWindow) {
      return { canceled: true }
    }
    const result = await dialog.showOpenDialog(mainWindow, {
      title: 'Choose an export folder',
      buttonLabel: 'Use this folder',
      properties: ['openDirectory', 'createDirectory']
    })
    const selected = result.filePaths[0]
    return result.canceled || !selected ? { canceled: true } : { canceled: false, path: selected }
  })

  ipcMain.handle('shell:openPath', async (_event, path: unknown): Promise<string> => {
    if (typeof path !== 'string' || !path) {
      return 'invalid path'
    }
    return shell.openPath(path)
  })

  ipcMain.handle('shell:showItemInFolder', (_event, path: unknown): void => {
    if (typeof path === 'string' && path) {
      shell.showItemInFolder(path)
    }
  })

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
