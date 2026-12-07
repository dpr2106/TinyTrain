import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { join, resolve } from 'node:path'

import { app } from 'electron'

import type {
  HistoryDeleteOptions,
  HistoryExportOptions,
  HistoryFilters,
  HistoryListOptions,
  PredictOptions,
  TrainOptions
} from '../shared/types'

type Json = Record<string, unknown>

interface Pending {
  resolve: (value: Json) => void
  reject: (error: Error) => void
}

export interface EngineError extends Error {
  code?: number
  kind?: string
}

export class EngineClient extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null
  private buffer = ''
  private nextId = 1
  private activeJobId: string | null = null
  private readonly pending = new Map<number, Pending>()

  private engineCommand(): { command: string; args: string[] } {
    if (app.isPackaged) {
      return {
        command: join(process.resourcesPath, 'engine', 'tinytrain-engine.exe'),
        args: ['serve']
      }
    }
    const projectDir =
      process.env['TINYTRAIN_ENGINE_DIR'] ?? resolve(app.getAppPath(), '..', 'engine')
    return {
      command: 'uv',
      args: ['run', '--project', projectDir, 'python', '-m', 'tinytrain_engine', 'serve']
    }
  }

  async start(): Promise<void> {
    if (this.child) {
      return
    }
    const { command, args } = this.engineCommand()
    this.emit('status', { state: 'starting' })
    const child = spawn(command, args, {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true
    })
    this.child = child
    child.stdout.setEncoding('utf8')
    child.stdout.on('data', (chunk: string) => this.onData(chunk))
    child.stderr.setEncoding('utf8')
    child.stderr.on('data', (chunk: string) => console.error('[engine]', chunk.trimEnd()))
    child.on('error', (error) => this.emit('status', { state: 'error', error: String(error) }))
    child.on('exit', (code) => {
      this.emit('status', { state: 'stopped', code })
      this.child = null
      this.activeJobId = null
      for (const entry of this.pending.values()) {
        entry.reject(new Error(`engine exited (${code ?? 'unknown'})`))
      }
      this.pending.clear()
    })
    this.emit('status', { state: 'running', pid: child.pid })
  }

  private onData(chunk: string): void {
    this.buffer += chunk
    let newline = this.buffer.indexOf('\n')
    while (newline >= 0) {
      const line = this.buffer.slice(0, newline).trim()
      this.buffer = this.buffer.slice(newline + 1)
      if (line) {
        try {
          this.handleMessage(JSON.parse(line) as Json)
        } catch {
          console.error('[engine] unparseable line', line)
        }
      }
      newline = this.buffer.indexOf('\n')
    }
  }

  private handleMessage(message: Json): void {
    const id = typeof message['id'] === 'number' ? message['id'] : null
    if (id !== null && ('result' in message || 'error' in message)) {
      const entry = this.pending.get(id)
      if (!entry) {
        return
      }
      this.pending.delete(id)
      if ('error' in message) {
        const payload =
          message['error'] && typeof message['error'] === 'object'
            ? (message['error'] as Json)
            : {}
        const data =
          payload['data'] && typeof payload['data'] === 'object'
            ? (payload['data'] as Json)
            : {}
        const error = new Error(String(payload['message'] ?? 'engine error')) as EngineError
        if (typeof payload['code'] === 'number') {
          error.code = payload['code']
        }
        if (typeof data['kind'] === 'string') {
          error.kind = data['kind']
        }
        entry.reject(error)
      } else {
        entry.resolve(message['result'] as Json)
      }
      return
    }
    if (typeof message['method'] === 'string') {
      this.emit('event', { method: message['method'], params: message['params'] })
    }
  }

  private request(method: string, params?: Json): Promise<Json> {
    const id = this.nextId++
    const payload: Json = { jsonrpc: '2.0', id, method }
    if (params) {
      payload['params'] = params
    }
    return new Promise<Json>((resolvePromise, rejectPromise) => {
      const child = this.child
      if (!child) {
        rejectPromise(new Error('engine is not running'))
        return
      }
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise })
      child.stdin.write(`${JSON.stringify(payload)}\n`)
    })
  }

  sampleDatasetPath(): string {
    return app.isPackaged
      ? join(process.resourcesPath, 'fixtures', 'iris.csv')
      : resolve(app.getAppPath(), '..', '..', 'fixtures', 'datasets', 'iris.csv')
  }

  handshake(): Promise<Json> {
    return this.request('system.handshake')
  }

  inspectDataset(path: string, target?: string): Promise<Json> {
    const params: Json = { path }
    if (target) {
      params['target'] = target
    }
    return this.request('dataset.inspect', params)
  }

  previewDataset(path: string, limit = 10): Promise<Json> {
    return this.request('dataset.preview', { path, limit })
  }

  train(options: TrainOptions): Promise<Json> {
    const jobId = `job-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    const params: Json = {
      jobId,
      dataset: { path: options.datasetPath, target: options.target, task: options.task },
      model: options.model,
      split: { testSize: options.testSize ?? 0.2, seed: options.seed ?? 42 }
    }
    if (options.dropColumns && options.dropColumns.length > 0) {
      params['dropColumns'] = options.dropColumns
    }
    if (options.exportDir) {
      params['output'] = { dir: options.exportDir }
    }
    if (options.cvFolds && options.cvFolds >= 2) {
      params['crossValidation'] = { folds: options.cvFolds }
    }
    if (options.tune) {
      params['tuning'] = {
        enabled: true,
        iterations: options.tuneIterations ?? 12,
        folds: options.tuneFolds ?? 3
      }
    }
    if (options.columns && Object.keys(options.columns).length > 0) {
      params['columns'] = options.columns
    }
    if (options.classWeight && options.classWeight !== 'none') {
      params['classWeight'] = options.classWeight
    }
    if (options.calibration && options.calibration !== 'none') {
      params['calibration'] = {
        method: options.calibration,
        folds: options.calibrationFolds ?? 3
      }
    }
    if (options.maxSeconds !== undefined) {
      params['options'] = { maxSeconds: options.maxSeconds }
    }
    this.activeJobId = jobId
    return this.request('training.start', params).finally(() => {
      if (this.activeJobId === jobId) {
        this.activeJobId = null
      }
    })
  }

  predict(options: PredictOptions): Promise<Json> {
    const jobId = `predict-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    const params: Json = {
      jobId,
      artifactPath: options.artifactPath,
      dataset: { path: options.datasetPath }
    }
    if (options.outputPath) {
      params['output'] = { path: options.outputPath }
    }
    if (options.columns && Object.keys(options.columns).length > 0) {
      params['columns'] = options.columns
    }
    if (options.previewLimit !== undefined) {
      params['previewLimit'] = options.previewLimit
    }
    this.activeJobId = jobId
    return this.request('prediction.start', params).finally(() => {
      if (this.activeJobId === jobId) {
        this.activeJobId = null
      }
    })
  }

  cancel(): Promise<Json> {
    const jobId = this.activeJobId
    if (!jobId) {
      return Promise.resolve({ cancelled: false, reason: 'no active job' })
    }
    const method = jobId.startsWith('predict-') ? 'prediction.cancel' : 'training.cancel'
    return this.request(method, { jobId })
  }

  private historyFilterParams(options: HistoryFilters): Json {
    const params: Json = {}
    if (options.task) {
      params['task'] = options.task
    }
    if (options.model) {
      params['model'] = options.model
    }
    if (options.jobId) {
      params['jobId'] = options.jobId
    }
    if (options.since) {
      params['since'] = options.since
    }
    if (options.before) {
      params['before'] = options.before
    }
    return params
  }

  listHistory(options: HistoryListOptions = {}): Promise<Json> {
    const params = this.historyFilterParams(options)
    if (options.limit !== undefined) {
      params['limit'] = options.limit
    }
    if (options.offset !== undefined) {
      params['offset'] = options.offset
    }
    return this.request('history.list', params)
  }

  deleteHistory(options: HistoryDeleteOptions): Promise<Json> {
    const params: Json = {}
    if (options.id !== undefined) {
      params['id'] = options.id
    }
    if (options.jobId) {
      params['jobId'] = options.jobId
    }
    return this.request('history.delete', params)
  }

  exportHistory(options: HistoryExportOptions): Promise<Json> {
    const params = this.historyFilterParams(options)
    params['path'] = options.path
    if (options.format) {
      params['format'] = options.format
    }
    if (options.limit !== undefined) {
      params['limit'] = options.limit
    }
    return this.request('history.export', params)
  }

  stop(): void {
    const child = this.child
    if (!child) {
      return
    }
    try {
      child.stdin.write(
        `${JSON.stringify({ jsonrpc: '2.0', id: this.nextId++, method: 'system.shutdown' })}\n`
      )
    } catch {
      // ignore: engine may already be gone
    }
    setTimeout(() => {
      if (child.exitCode === null) {
        child.kill()
      }
    }, 750)
  }
}
