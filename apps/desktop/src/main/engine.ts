import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { join, resolve } from 'node:path'

import { app } from 'electron'

type Json = Record<string, unknown>

interface Pending {
  resolve: (value: Json) => void
  reject: (error: Error) => void
}

export class EngineClient extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null
  private buffer = ''
  private nextId = 1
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
        entry.reject(new Error(JSON.stringify(message['error'])))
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

  handshake(): Promise<Json> {
    return this.request('system.handshake')
  }

  trainDemo(): Promise<Json> {
    const csvPath = app.isPackaged
      ? join(process.resourcesPath, 'fixtures', 'iris.csv')
      : resolve(app.getAppPath(), '..', '..', 'fixtures', 'datasets', 'iris.csv')
    return this.request('training.start', {
      jobId: `job-${Date.now()}`,
      dataset: { path: csvPath, target: 'species', task: 'auto' },
      model: 'logistic_regression',
      split: { testSize: 0.2, seed: 42 }
    })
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
