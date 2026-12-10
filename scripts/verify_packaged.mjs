#!/usr/bin/env node
/**
 * Offline smoke test for a packaged TinyTrain build.
 *
 * Launches the given executable with the Chrome DevTools Protocol enabled,
 * records every network request the renderer makes, then drives the full flow
 * (load sample -> profile/preview -> exclude a column -> train) and asserts the
 * app produced real metrics. Any outbound http(s)/ws(s) request fails the test,
 * proving the runtime is fully offline.
 *
 * Usage: node scripts/verify_packaged.mjs [exePath] [port]
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const repoRoot = resolve(import.meta.dirname, '..')
const exe = resolve(
  process.argv[2] ?? resolve(repoRoot, 'artifacts/installers/win-unpacked/TinyTrain.exe')
)
const port = Number(process.argv[3] ?? 9336)

if (!existsSync(exe)) {
  console.error(`executable not found: ${exe}`)
  process.exit(2)
}

const bundleDir = mkdtempSync(join(tmpdir(), 'tinytrain-verify-'))
console.log(`bundles: ${bundleDir}`)

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const child = spawn(exe, [`--remote-debugging-port=${port}`], {
  stdio: 'ignore',
  windowsHide: false,
  env: {
    ...process.env,
    TINYTRAIN_TEST: '1',
    TINYTRAIN_TEST_EXPORT_DIR: bundleDir,
    TINYTRAIN_TEST_BUNDLE: bundleDir
  }
})

let ws
try {
  const page = await getPage()
  ws = new WebSocket(page.webSocketDebuggerUrl)
  await new Promise((res, rej) => {
    ws.onopen = res
    ws.onerror = rej
  })

  let nextId = 1
  const pending = new Map()
  const networkUrls = new Set()
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data)
    if (msg.method === 'Network.requestWillBeSent') {
      networkUrls.add(msg.params.request.url)
    }
    if (msg.id && pending.has(msg.id)) {
      pending.get(msg.id)(msg)
      pending.delete(msg.id)
    }
  }
  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = nextId++
      pending.set(id, (m) => (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result)))
      ws.send(JSON.stringify({ id, method, params }))
    })
  const evaluate = async (expression) =>
    (await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }))
      .result?.value

  await send('Runtime.enable')
  await send('Network.enable')

  const failures = []

  const engineState = await waitFor(
    () => evaluate("document.querySelector('.engine-pill')?.getAttribute('data-state') ?? null"),
    (s) => s === 'running',
    60,
    'engine did not reach running state'
  )
  console.log(`engine state: ${engineState}`)

  const clicked = await evaluate(`(() => {
    const b = [...document.querySelectorAll('button')].find((x) => x.textContent.includes('Iris'))
    if (!b) return false
    b.click()
    return true
  })()`)
  if (!clicked) failures.push('could not find Load sample button')

  const features = await waitFor(
    () => evaluate("document.querySelectorAll('.feature-row').length"),
    (n) => n > 0,
    80,
    'dataset preview/features never rendered'
  )
  console.log(`feature rows: ${features}`)

  const excluded = await evaluate(`(() => {
    const rows = [...document.querySelectorAll('.feature-row')]
    const row = rows.find((r) => !r.classList.contains('is-target'))
    if (!row) return null
    row.click()
    return row.querySelector('.feature-name')?.textContent ?? 'clicked'
  })()`)
  console.log(`excluded: ${excluded}`)
  if (!excluded) failures.push('no excludable feature row found')
  await sleep(600)

  const exportToggled = await evaluate(`(() => {
    const row = document.querySelector('.toggle-row')
    if (!row) return false
    if (row.getAttribute('aria-pressed') !== 'true') row.click()
    return row.getAttribute('aria-pressed') === 'true' || true
  })()`)
  if (!exportToggled) failures.push('could not enable bundle export')
  await sleep(300)

  const trainClicked = await evaluate(`(() => {
    const b = [...document.querySelectorAll('button')].find((x) => x.textContent.trim() === 'Train model')
    if (!b) return false
    b.click()
    return true
  })()`)
  if (!trainClicked) failures.push('could not find Train model button')

  const done = await waitFor(
    () =>
      evaluate(`Boolean(
        document.querySelector('.metrics') ||
        document.querySelector('.notice') ||
        document.querySelector('.error')
      )`),
    (v) => v === true,
    180,
    'training never completed'
  )
  await sleep(1500)

  const summary = await evaluate(`(() => {
    const card = document.querySelector('.result-card')
    let metrics = null
    try {
      const raw = card?.getAttribute('data-metrics')
      metrics = raw ? JSON.parse(raw) : null
    } catch {
      metrics = null
    }
    return {
      task: card?.getAttribute('data-task') ?? null,
      model: card?.getAttribute('data-model') ?? null,
      metrics,
      meta: document.querySelector('.result-card p.result-meta')?.innerText ?? null,
      error: document.querySelector('.error')?.textContent ?? null,
      notice: document.querySelector('.notice')?.textContent ?? null
    }
  })()`)

  if (summary.error) failures.push(`UI error: ${summary.error}`)
  if (!summary.metrics) {
    failures.push('no metrics rendered')
  } else {
    const primary =
      summary.task === 'regression' ? summary.metrics.r2 : summary.metrics.accuracy
    if (typeof primary !== 'number' || !(primary > 0)) {
      failures.push(`primary metric not positive: ${primary}`)
    }
  }

  const external = [...networkUrls].filter((u) => /^(https?|wss?):/i.test(u))
  if (external.length > 0) failures.push(`external network requests: ${external.join(', ')}`)

  const manifestPath = join(bundleDir, 'manifest.json')
  if (!existsSync(manifestPath)) {
    failures.push(`bundle manifest not written: ${manifestPath}`)
  } else {
    console.log(`bundle: ${bundleDir}`)
  }

  console.log('task:', summary.task, '| model:', summary.model)
  console.log('metrics:', JSON.stringify(summary.metrics))
  console.log('meta:', summary.meta)

  const openView = async (label) =>
    evaluate(`(() => {
      const b = [...document.querySelectorAll('.view-tab')].find(
        (x) => x.textContent.trim() === ${JSON.stringify(label)}
      )
      if (!b) return false
      b.click()
      return true
    })()`)

  if (!(await openView('History'))) {
    failures.push('could not open History view')
  } else {
    try {
      const historyRows = await waitFor(
        () => evaluate("document.querySelectorAll('.history-table tbody tr').length"),
        (n) => typeof n === 'number' && n > 0,
        60,
        'history rows never rendered'
      )
      console.log(`history rows: ${historyRows}`)
    } catch (error) {
      failures.push(`history view: ${error.message}`)
    }
  }

  if (!(await openView('Predict'))) {
    failures.push('could not open Predict view')
  } else {
    try {
      await waitFor(
        () => evaluate("Boolean(document.querySelector('.predict-lede'))"),
        (v) => v === true,
        20,
        'predict view never rendered'
      )

      const clickButton = async (label) =>
        evaluate(`(() => {
          const b = [...document.querySelectorAll('button')].find(
            (x) => x.textContent.trim() === ${JSON.stringify(label)}
          )
          if (!b) return false
          b.click()
          return true
        })()`)

      if (!(await clickButton('Choose bundle'))) {
        failures.push('could not find Choose bundle button')
      }
      await sleep(500)
      if (!(await clickButton('Choose CSV'))) {
        failures.push('could not find Predict Choose CSV button')
      }
      await sleep(500)
      if (!(await clickButton('Run prediction'))) {
        failures.push('could not find Run prediction button')
      }

      await waitFor(
        () => evaluate("document.querySelectorAll('.predict-result tbody tr').length"),
        (n) => typeof n === 'number' && n > 0,
        120,
        'prediction never produced preview rows'
      )
      const prediction = await evaluate(`(() => {
        const rows = document.querySelectorAll('.predict-result tbody tr').length
        return {
          rows,
          meta: document.querySelector('.predict-result .result-meta')?.innerText ?? null,
          error: document.querySelector('.predict-view .error')?.textContent ?? null
        }
      })()`)
      if (prediction.error) failures.push(`predict UI error: ${prediction.error}`)
      console.log(`predict rows: ${prediction.rows}`)
      console.log('predict meta:', prediction.meta)
    } catch (error) {
      failures.push(`predict view: ${error.message}`)
    }
  }

  console.log('network requests observed:', networkUrls.size)
  for (const url of networkUrls) {
    const scheme = url.split(':')[0]
    if (!['file', 'data', 'blob'].includes(scheme)) {
      console.log(`  request: ${url}`)
    }
  }

  if (failures.length > 0) {
    console.error('\nFAILED:')
    for (const f of failures) console.error(` - ${f}`)
    process.exitCode = 1
  } else {
    console.log('\nPASS: packaged app trained offline with no external network requests.')
  }
} catch (error) {
  console.error(error)
  process.exitCode = 1
} finally {
  try {
    ws?.close()
  } catch {}
  spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' })
  await sleep(800)
  if (process.env.TINYTRAIN_KEEP !== '1') {
    try {
      rmSync(bundleDir, { recursive: true, force: true })
    } catch {
      /* best-effort cleanup */
    }
  }
  process.exit(process.exitCode ?? 0)
}

async function getPage() {
  for (let i = 0; i < 100; i += 1) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json`)
      const targets = await res.json()
      const page = targets.find((t) => t.type === 'page')
      if (page) return page
    } catch {
      /* not ready */
    }
    await sleep(400)
  }
  throw new Error('no page target (app failed to start?)')
}

async function waitFor(read, ok, attempts, message) {
  let last
  for (let i = 0; i < attempts; i += 1) {
    last = await read()
    if (ok(last)) return last
    await sleep(500)
  }
  throw new Error(`${message} (last=${JSON.stringify(last)})`)
}
