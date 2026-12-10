import { readFile, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

import type {
  BundleManifest,
  BundleManifestResponse,
  ColumnOverride,
  DatasetPreview,
  DatasetProfile,
  EngineErrorInfo,
  EngineRestartResponse,
  HistoryDeleteOptions,
  HistoryDeleteResponse,
  HistoryExportOptions,
  HistoryExportResponse,
  HistoryListOptions,
  HistoryListResponse,
  HistoryListResult,
  InspectResponse,
  PathChoice,
  PredictOptions,
  SaveDialogOptions,
  SaveTextOptions,
  SaveTextResponse,
  PredictResponse,
  PredictionResultPayload,
  PreviewResponse,
  TrainOptions,
  TrainResponse
} from '../shared/types'
import { EngineClient, type EngineError } from './engine'

let mainWindow: BrowserWindow | null = null
let lastStatus: unknown = null
const engine = new EngineClient()

function testMode(): boolean {
  return process.env['TINYTRAIN_TEST'] === '1'
}

function testOverride(name: string): string | null {
  if (!testMode()) {
    return null
  }
  const value = process.env[name]
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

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

function normalizeColumns(value: unknown): Record<string, ColumnOverride> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined
  }
  const columns: Record<string, ColumnOverride> = {}
  for (const [name, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!name || !raw || typeof raw !== 'object') {
      continue
    }
    const input = raw as { rename?: unknown; type?: unknown }
    const entry: ColumnOverride = {}
    if (typeof input.rename === 'string' && input.rename.trim()) {
      entry.rename = input.rename.trim()
    }
    if (
      input.type === 'numeric' ||
      input.type === 'categorical' ||
      input.type === 'ignore'
    ) {
      entry.type = input.type
    }
    if (entry.rename || entry.type) {
      columns[name] = entry
    }
  }
  return Object.keys(columns).length > 0 ? columns : undefined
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
  if (typeof input.testSize === 'number' && input.testSize > 0 && input.testSize < 1) {
    options.testSize = input.testSize
  }
  if (typeof input.seed === 'number' && Number.isInteger(input.seed)) {
    options.seed = input.seed
  }
  if (typeof input.cvFolds === 'number' && Number.isInteger(input.cvFolds)) {
    options.cvFolds = input.cvFolds
  }
  if (typeof input.tune === 'boolean') {
    options.tune = input.tune
  }
  if (typeof input.tuneIterations === 'number' && Number.isInteger(input.tuneIterations)) {
    options.tuneIterations = input.tuneIterations
  }
  if (typeof input.tuneFolds === 'number' && Number.isInteger(input.tuneFolds)) {
    options.tuneFolds = input.tuneFolds
  }
  const columns = normalizeColumns(input.columns)
  if (columns) {
    options.columns = columns
  }
  if (input.classWeight === 'balanced' || input.classWeight === 'none') {
    options.classWeight = input.classWeight
  }
  if (
    input.calibration === 'sigmoid' ||
    input.calibration === 'isotonic' ||
    input.calibration === 'none'
  ) {
    options.calibration = input.calibration
  }
  if (
    typeof input.calibrationFolds === 'number' &&
    Number.isInteger(input.calibrationFolds)
  ) {
    options.calibrationFolds = input.calibrationFolds
  }
  if (
    typeof input.maxSeconds === 'number' &&
    Number.isInteger(input.maxSeconds) &&
    input.maxSeconds >= 1
  ) {
    options.maxSeconds = input.maxSeconds
  }
  return options
}

function normalizePredictOptions(value: unknown): PredictOptions | null {
  if (!value || typeof value !== 'object') {
    return null
  }
  const input = value as Partial<PredictOptions>
  if (typeof input.artifactPath !== 'string' || !input.artifactPath) {
    return null
  }
  if (typeof input.datasetPath !== 'string' || !input.datasetPath) {
    return null
  }
  const options: PredictOptions = {
    artifactPath: input.artifactPath,
    datasetPath: input.datasetPath
  }
  if (typeof input.outputPath === 'string' && input.outputPath) {
    options.outputPath = input.outputPath
  }
  if (typeof input.previewLimit === 'number' && Number.isInteger(input.previewLimit)) {
    options.previewLimit = input.previewLimit
  }
  const columns = normalizeColumns(input.columns)
  if (columns) {
    options.columns = columns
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

  ipcMain.handle('engine:predict', async (_event, value: unknown): Promise<PredictResponse> => {
    const options = normalizePredictOptions(value)
    if (!options) {
      return {
        ok: false,
        error: {
          message: 'A bundle path and dataset path are required.',
          kind: 'request.invalid'
        }
      }
    }
    try {
      const result = (await engine.predict(options)) as unknown as PredictionResultPayload
      return { ok: true, result }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle('engine:cancel', () => engine.cancel())

  ipcMain.handle('engine:restart', async (): Promise<EngineRestartResponse> => {
    try {
      engine.stop()
      await new Promise((resolve) => setTimeout(resolve, 1000))
      await engine.start()
      await new Promise((resolve) => setTimeout(resolve, 300))
      const handshake = await engine.handshake()
      return { ok: true, handshake: handshake as Record<string, unknown> }
    } catch (error) {
      return { ok: false, error: describeError(error) }
    }
  })

  ipcMain.handle(
    'bundle:manifest',
    async (_event, value: unknown): Promise<BundleManifestResponse> => {
      const input =
        value && typeof value === 'object' ? (value as { path?: unknown }) : {}
      if (typeof input.path !== 'string' || !input.path) {
        return {
          ok: false,
          error: { message: 'A bundle path is required.', kind: 'request.invalid' }
        }
      }
      try {
        const folder = input.path.endsWith('.joblib')
          ? dirname(input.path)
          : input.path
        const raw = await readFile(join(folder, 'manifest.json'), 'utf8')
        const manifest = JSON.parse(raw) as BundleManifest
        return { ok: true, manifest }
      } catch (error) {
        return { ok: false, error: describeError(error) }
      }
    }
  )

  ipcMain.handle(
    'history:list',
    async (_event, value: unknown): Promise<HistoryListResponse> => {
      try {
        const input =
          value && typeof value === 'object' ? (value as HistoryListOptions) : {}
        const result = (await engine.listHistory(input)) as unknown as HistoryListResult
        return { ok: true, result }
      } catch (error) {
        return { ok: false, error: describeError(error) }
      }
    }
  )

  ipcMain.handle(
    'history:delete',
    async (_event, value: unknown): Promise<HistoryDeleteResponse> => {
      try {
        const input =
          value && typeof value === 'object' ? (value as HistoryDeleteOptions) : {}
        if (input.id === undefined && !input.jobId) {
          return {
            ok: false,
            error: { message: 'An id or jobId is required.', kind: 'request.invalid' }
          }
        }
        const result = (await engine.deleteHistory(input)) as unknown as { deleted: number }
        return { ok: true, result }
      } catch (error) {
        return { ok: false, error: describeError(error) }
      }
    }
  )

  ipcMain.handle(
    'history:export',
    async (_event, value: unknown): Promise<HistoryExportResponse> => {
      try {
        const input =
          value && typeof value === 'object' ? (value as Partial<HistoryExportOptions>) : {}
        if (typeof input.path !== 'string' || !input.path) {
          return {
            ok: false,
            error: { message: 'An export path is required.', kind: 'request.invalid' }
          }
        }
        const result = (await engine.exportHistory(
          input as HistoryExportOptions
        )) as unknown as { path: string; count: number }
        return { ok: true, result }
      } catch (error) {
        return { ok: false, error: describeError(error) }
      }
    }
  )

  ipcMain.handle('dataset:samplePath', () => engine.sampleDatasetPath())

  ipcMain.handle('dataset:chooseFile', async (): Promise<PathChoice> => {
    const override = testOverride('TINYTRAIN_TEST_CSV')
    if (override) {
      return { canceled: false, path: override }
    }
    if (testMode()) {
      return { canceled: false, path: engine.sampleDatasetPath() }
    }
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
    const override = testOverride('TINYTRAIN_TEST_EXPORT_DIR')
    if (override) {
      return { canceled: false, path: override }
    }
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

  ipcMain.handle('dialog:chooseBundle', async (): Promise<PathChoice> => {
    const override = testOverride('TINYTRAIN_TEST_BUNDLE')
    if (override) {
      return { canceled: false, path: override }
    }
    if (!mainWindow) {
      return { canceled: true }
    }
    const result = await dialog.showOpenDialog(mainWindow, {
      title: 'Choose a model bundle folder',
      buttonLabel: 'Open bundle',
      properties: ['openDirectory']
    })
    const selected = result.filePaths[0]
    return result.canceled || !selected ? { canceled: true } : { canceled: false, path: selected }
  })

  ipcMain.handle(
    'dialog:chooseSave',
    async (_event, value: unknown): Promise<PathChoice> => {
      const override = testOverride('TINYTRAIN_TEST_SAVE_PATH')
      if (override) {
        return { canceled: false, path: override }
      }
      if (!mainWindow) {
        return { canceled: true }
      }
      const input =
        value && typeof value === 'object' ? (value as SaveDialogOptions) : {}
      const options: Electron.SaveDialogOptions = {
        title: input.title ?? 'Save file',
        buttonLabel: 'Save'
      }
      if (typeof input.defaultPath === 'string' && input.defaultPath) {
        options.defaultPath = input.defaultPath
      }
      if (Array.isArray(input.filters) && input.filters.length > 0) {
        options.filters = input.filters
      }
      const result = await dialog.showSaveDialog(mainWindow, options)
      return result.canceled || !result.filePath
        ? { canceled: true }
        : { canceled: false, path: result.filePath }
    }
  )

  ipcMain.handle(
    'file:saveText',
    async (_event, value: unknown): Promise<SaveTextResponse> => {
      try {
        const input =
          value && typeof value === 'object' ? (value as Partial<SaveTextOptions>) : {}
        if (typeof input.path !== 'string' || !input.path || typeof input.contents !== 'string') {
          return {
            ok: false,
            error: { message: 'A path and contents are required.', kind: 'request.invalid' }
          }
        }
        await writeFile(input.path, input.contents, 'utf8')
        return { ok: true, result: { path: input.path } }
      } catch (error) {
        return { ok: false, error: describeError(error) }
      }
    }
  )

  ipcMain.handle('shell:openPath', async (_event, path: unknown): Promise<string> => {    if (typeof path !== 'string' || !path) {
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
