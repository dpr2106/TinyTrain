import { join } from 'node:path'

import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

import type {
  DatasetPreview,
  DatasetProfile,
  EngineErrorInfo,
  InspectResponse,
  PathChoice,
  PreviewResponse,
  TrainOptions,
  TrainResponse
} from '../shared/types'
import { EngineClient, type EngineError } from './engine'

let mainWindow: BrowserWindow | null = null
let lastStatus: unknown = null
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
      sandbox: false,
      backgroundThrottling: false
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

function normalizeOptions(value: unknown): TrainOptions | null {
  if (!value || typeof value !== 'object') {
    return null
  }
  const input = value as Partial<TrainOptions>
  if (typeof input.datasetPath !== 'string' || !input.datasetPath) {
    return null
  }
  if (typeof input.target !== 'string' || !input.target) {
    return null
  }
  const task =
    input.task === 'classification' || input.task === 'regression' ? input.task : 'auto'
  const options: TrainOptions = {
    datasetPath: input.datasetPath,
    target: input.target,
    model: typeof input.model === 'string' && input.model ? input.model : 'logistic_regression',
    task
  }
  if (Array.isArray(input.dropColumns)) {
    const dropColumns = input.dropColumns.filter(
      (column): column is string => typeof column === 'string' && column.length > 0
    )
    if (dropColumns.length > 0) {
      options.dropColumns = dropColumns
    }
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
  engine.on('status', (status: unknown) => {
    lastStatus = status
    mainWindow?.webContents.send('engine:status', status)
  })

  ipcMain.handle('engine:status', () => lastStatus ?? { state: 'starting' })
  ipcMain.handle('engine:handshake', () => engine.handshake())

  ipcMain.handle('engine:train', async (_event, value: unknown): Promise<TrainResponse> => {
    const options = normalizeOptions(value)
    if (!options) {
      return {
        ok: false,
        error: { message: 'A dataset path and target column are required.', kind: 'request.invalid' }
      }
    }
    try {
      return { ok: true, result: await engine.train(options) }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle('engine:cancel', () => engine.cancel())

  ipcMain.handle('dataset:samplePath', () => engine.sampleDatasetPath())

  ipcMain.handle('dataset:chooseFile', async (): Promise<PathChoice> => {
    if (!mainWindow) {
      return { canceled: true }
    }
    const result = await dialog.showOpenDialog(mainWindow, {
      title: 'Choose a CSV dataset',
      buttonLabel: 'Open dataset',
      properties: ['openFile'],
      filters: [{ name: 'Tabular data', extensions: ['csv', 'tsv', 'txt'] }]
    })
    const selected = result.filePaths[0]
    return result.canceled || !selected ? { canceled: true } : { canceled: false, path: selected }
  })

  ipcMain.handle('dataset:inspect', async (_event, value: unknown): Promise<InspectResponse> => {
    try {
      const input =
        value && typeof value === 'object'
          ? (value as { path?: unknown; target?: unknown })
          : {}
      if (typeof input.path !== 'string' || !input.path) {
        return {
          ok: false,
          error: { message: 'A dataset path is required.', kind: 'request.invalid' }
        }
      }
      const target = typeof input.target === 'string' && input.target ? input.target : undefined
      const profile = (await engine.inspectDataset(input.path, target)) as unknown as DatasetProfile
      return { ok: true, profile }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle('dataset:preview', async (_event, value: unknown): Promise<PreviewResponse> => {
    try {
      const input =
        value && typeof value === 'object'
          ? (value as { path?: unknown; limit?: unknown })
          : {}
      if (typeof input.path !== 'string' || !input.path) {
        return {
          ok: false,
          error: { message: 'A dataset path is required.', kind: 'request.invalid' }
        }
      }
      const limit =
        typeof input.limit === 'number' && Number.isFinite(input.limit) ? input.limit : 10
      const preview = (await engine.previewDataset(
        input.path,
        limit
      )) as unknown as DatasetPreview
      return { ok: true, preview }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle('dialog:chooseDirectory', async (): Promise<PathChoice> => {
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
