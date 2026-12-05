import { useCallback, useEffect, useState, type JSX } from 'react'

import type { DatasetProfile, Task } from '../../shared/types'

type Json = Record<string, any>

interface ProgressState {
  phase: string
  progress: number
  message?: string
}

interface FeatureImportance {
  feature: string
  importance: number
}

const TASKS: Array<{ value: Task; label: string }> = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'classification', label: 'Classification' },
  { value: 'regression', label: 'Regression' }
]

function prettyModel(id: string): string {
  return id
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}

function Metric({
  label,
  value,
  percent = false
}: {
  label: string
  value: unknown
  percent?: boolean
}): JSX.Element {
  let display = '—'
  if (typeof value === 'number' && Number.isFinite(value)) {
    display = percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(3)
  } else if (typeof value === 'string') {
    display = value
  }
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{display}</strong>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string | number }): JSX.Element {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function parseModels(handshake: Json | null): string[] {
  const capabilities = handshake?.['capabilities'] as Json | undefined
  const models = capabilities?.['models']
  return Array.isArray(models)
    ? models.filter((item): item is string => typeof item === 'string')
    : []
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export default function App(): JSX.Element {
  const [status, setStatus] = useState<Json | null>(null)
  const [handshake, setHandshake] = useState<Json | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState('')
  const [task, setTask] = useState<Task>('auto')

  const [datasetPath, setDatasetPath] = useState<string | null>(null)
  const [profile, setProfile] = useState<DatasetProfile | null>(null)
  const [target, setTarget] = useState('')
  const [inspecting, setInspecting] = useState(false)

  const [exportEnabled, setExportEnabled] = useState(false)
  const [exportDir, setExportDir] = useState<string | null>(null)

  const [progress, setProgress] = useState<ProgressState | null>(null)
  const [result, setResult] = useState<Json | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  useEffect(() => {
    const offStatus = window.tinytrain.onStatus((value) => setStatus(value as Json))
    const offEvent = window.tinytrain.onEvent((value) => {
      const event = value as { method: string; params: ProgressState }
      if (event.method === 'training.progress') {
        setProgress(event.params)
      }
    })
    window.tinytrain
      .handshake()
      .then((value) => {
        const payload = value as Json
        setHandshake(payload)
        const available = parseModels(payload)
        setModels(available)
        setModel((current) => {
          if (current) {
            return current
          }
          return available.includes('logistic_regression')
            ? 'logistic_regression'
            : (available[0] ?? '')
        })
      })
      .catch((err: unknown) => setError(String(err)))
    return () => {
      offStatus()
      offEvent()
    }
  }, [])

  const inspect = useCallback(async (path: string): Promise<void> => {
    setInspecting(true)
    setError(null)
    setNotice(null)
    setResult(null)
    setProgress(null)
    setProfile(null)
    setTarget('')
    try {
      const response = await window.tinytrain.inspectDataset({ path })
      if (response.ok) {
        setProfile(response.profile)
        const suggested =
          response.profile.suggestedTarget ?? response.profile.columns[0]?.name ?? ''
        setTarget(suggested)
      } else {
        setDatasetPath(null)
        setError(response.error.message)
      }
    } catch (err) {
      setDatasetPath(null)
      setError(String(err))
    } finally {
      setInspecting(false)
    }
  }, [])

  const chooseCsv = useCallback(async (): Promise<void> => {
    try {
      const choice = await window.tinytrain.chooseCsv()
      if (choice.canceled || !choice.path) {
        return
      }
      setDatasetPath(choice.path)
      await inspect(choice.path)
    } catch (err) {
      setError(String(err))
    }
  }, [inspect])

  const loadSample = useCallback(async (): Promise<void> => {
    try {
      const path = await window.tinytrain.sampleDatasetPath()
      setDatasetPath(path)
      await inspect(path)
    } catch (err) {
      setError(String(err))
    }
  }, [inspect])

  const chooseExportDir = useCallback(async (): Promise<string | null> => {
    try {
      const choice = await window.tinytrain.chooseDirectory()
      if (choice.canceled || !choice.path) {
        return null
      }
      setExportDir(choice.path)
      return choice.path
    } catch (err) {
      setError(String(err))
      return null
    }
  }, [])

  const run = useCallback(async (): Promise<void> => {
    if (!datasetPath || !target) {
      setError('Choose a dataset and a target column first.')
      return
    }
    if (!model) {
      setError('No model is available from the engine.')
      return
    }
    setRunning(true)
    setError(null)
    setNotice(null)
    setResult(null)
    setProgress(null)
    try {
      let destination = exportDir
      if (exportEnabled && !destination) {
        destination = await chooseExportDir()
      }
      if (exportEnabled && !destination) {
        return
      }
      const response = await window.tinytrain.train({
        datasetPath,
        target,
        model,
        task,
        ...(exportEnabled && destination ? { exportDir: destination } : {})
      })
      if (response.ok) {
        setResult(response.result)
      } else if (response.error.kind === 'training.cancelled') {
        setNotice('Training cancelled.')
      } else {
        setError(response.error.message)
      }
    } catch (err) {
      setError(String(err))
    } finally {
      setRunning(false)
    }
  }, [chooseExportDir, datasetPath, exportDir, exportEnabled, model, target, task])

  const cancel = useCallback(async (): Promise<void> => {
    try {
      await window.tinytrain.cancel()
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const state = status?.['state'] ? String(status['state']) : 'connecting…'
  const engineReady = state === 'running' && Boolean(handshake)
  const canTrain = engineReady && Boolean(datasetPath) && Boolean(target) && Boolean(model) && !inspecting
  const metrics = (result?.['metrics'] as Json | undefined) ?? undefined
  const rows = (result?.['rows'] as Json | undefined) ?? undefined
  const artifacts = (result?.['artifacts'] as Json | undefined) ?? undefined
  const resultTask = typeof result?.['task'] === 'string' ? String(result['task']) : null
  const importance: FeatureImportance[] = Array.isArray(result?.['featureImportance'])
    ? (result['featureImportance'] as FeatureImportance[]).slice(0, 6)
    : []
  const bundleDir =
    typeof artifacts?.['bundleDir'] === 'string' ? String(artifacts['bundleDir']) : null
  const reportPath =
    typeof artifacts?.['reportPath'] === 'string' ? String(artifacts['reportPath']) : null
  const targetColumn = profile?.columns.find((column) => column.name === target)
  const detectedTask = targetColumn?.inferredTask ?? null

  return (
    <div className="app">
      <header className="hero">
        <h1>TinyTrain</h1>
        <p>Offline CPU training for tabular data — bring a CSV, train, and export.</p>
      </header>

      <section className="card">
        <h2>Engine</h2>
        <p>
          Status: <strong>{state}</strong>
        </p>
        {handshake && (
          <p className="muted">
            engine v{String(handshake['engineVersion'])} · protocol v
            {String(handshake['protocolVersion'])} · {models.length} models
          </p>
        )}
      </section>

      <section className="card">
        <h2>Dataset</h2>
        <div className="actions">
          <button
            type="button"
            className="secondary"
            onClick={() => void chooseCsv()}
            disabled={running || inspecting}
          >
            Choose CSV…
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => void loadSample()}
            disabled={running || inspecting}
          >
            Load sample (Iris)
          </button>
        </div>

        {datasetPath && <p className="muted path">{datasetPath}</p>}
        {inspecting && <p className="muted">Inspecting dataset…</p>}

        {profile && (
          <>
            <div className="stats">
              <Stat label="Rows" value={profile.rows.toLocaleString()} />
              <Stat label="Columns" value={profile.columnCount} />
              <Stat label="Numeric" value={profile.numericColumns} />
              <Stat label="Categorical" value={profile.categoricalColumns} />
              <Stat label="Missing cells" value={profile.missingCells.toLocaleString()} />
            </div>

            <div className="column-table">
              <div className="column-row head">
                <span>Column</span>
                <span>Type</span>
                <span>Missing</span>
                <span>Unique</span>
                <span>Looks like</span>
              </div>
              {profile.columns.map((column) => (
                <div
                  className={`column-row${column.name === target ? ' selected' : ''}`}
                  key={column.name}
                >
                  <span className="column-name">{column.name}</span>
                  <span className="muted">{column.numeric ? 'numeric' : 'categorical'}</span>
                  <span>{column.missing}</span>
                  <span>{column.unique}</span>
                  <span className="muted">{column.inferredTask ?? '—'}</span>
                </div>
              ))}
            </div>
            <p className="muted path">Parquet cache: {profile.parquetPath}</p>
          </>
        )}

        {!profile && !inspecting && (
          <p className="muted">
            Choose a CSV file or load the bundled Iris sample to begin.
          </p>
        )}
      </section>

      <section className="card">
        <h2>Configuration</h2>
        <div className="field-grid">
          <label className="field">
            <span>Target column</span>
            <select
              value={target}
              onChange={(event) => {
                setTarget(event.target.value)
                setResult(null)
                setNotice(null)
                setError(null)
              }}
              disabled={running || !profile}
            >
              {!profile && <option value="">Choose a dataset first</option>}
              {profile?.columns.map((column) => (
                <option key={column.name} value={column.name}>
                  {column.name}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Task</span>
            <select
              value={task}
              onChange={(event) => setTask(event.target.value as Task)}
              disabled={running}
            >
              {TASKS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
            {detectedTask && <small className="muted">Detected: {detectedTask}</small>}
          </label>

          <label className="field">
            <span>Model</span>
            <select
              value={model}
              onChange={(event) => setModel(event.target.value)}
              disabled={running || models.length === 0}
            >
              {models.map((id) => (
                <option key={id} value={id}>
                  {prettyModel(id)}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="check">
          <input
            type="checkbox"
            checked={exportEnabled}
            onChange={(event) => setExportEnabled(event.target.checked)}
            disabled={running}
          />
          <span>Export model bundle + HTML report</span>
        </label>

        {exportEnabled && (
          <div className="export-row">
            <button
              type="button"
              className="secondary"
              onClick={() => void chooseExportDir()}
              disabled={running}
            >
              Choose folder…
            </button>
            <span className="muted path">{exportDir ?? 'No folder selected'}</span>
          </div>
        )}

        <div className="actions">
          <button onClick={() => void run()} disabled={running || !canTrain}>
            {running ? 'Training…' : 'Train model'}
          </button>
          {running && (
            <button type="button" className="danger" onClick={() => void cancel()}>
              Cancel
            </button>
          )}
        </div>

        {progress && (
          <>
            <div className="progress" aria-label="training progress">
              <div
                className="bar"
                style={{ width: `${Math.round(Math.max(0, Math.min(1, progress.progress)) * 100)}%` }}
              />
            </div>
            <p className="muted">
              {progress.phase} — {progress.message ?? ''}
            </p>
          </>
        )}

        {notice && <p className="notice">{notice}</p>}
        {error && <p className="error">{error}</p>}
      </section>

      {result && (
        <section className="card">
          <h2>Result</h2>
          <p className="muted">
            {String(result['modelLabel'])} · target {String(result['target'])}
            {rows
              ? ` · ${String(rows['train'])} train / ${String(rows['test'])} test`
              : ''}
          </p>

          {metrics && resultTask === 'regression' ? (
            <div className="metrics">
              <Metric label="R²" value={metrics['r2']} />
              <Metric label="RMSE" value={metrics['rmse']} />
              <Metric label="MAE" value={metrics['mae']} />
              {asNumber(metrics['mape']) !== null && (
                <Metric label="MAPE" value={metrics['mape']} percent />
              )}
            </div>
          ) : (
            metrics && (
              <div className="metrics">
                <Metric label="Accuracy" value={metrics['accuracy']} />
                <Metric label="Balanced acc." value={metrics['balancedAccuracy']} />
                <Metric label="Macro F1" value={metrics['f1Macro']} />
                {asNumber(metrics['rocAuc']) !== null && (
                  <Metric label="ROC AUC" value={metrics['rocAuc']} />
                )}
              </div>
            )
          )}

          {importance.length > 0 && (
            <div className="importance">
              <h3>Top features</h3>
              {importance.map((entry) => (
                <div className="importance-row" key={entry.feature}>
                  <span className="importance-label">{entry.feature}</span>
                  <span className="importance-bar">
                    <span
                      style={{
                        width: `${Math.round(
                          Math.max(0, Math.min(1, Math.abs(entry.importance))) * 100
                        )}%`
                      }}
                    />
                  </span>
                  <span className="importance-value">{entry.importance.toFixed(2)}</span>
                </div>
              ))}
            </div>
          )}

          {artifacts && (
            <div className="artifacts">
              <h3>Exported artifacts</h3>
              <div className="actions">
                {reportPath && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void window.tinytrain.openPath(reportPath)}
                  >
                    Open report
                  </button>
                )}
                {bundleDir && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void window.tinytrain.openPath(bundleDir)}
                  >
                    Open model folder
                  </button>
                )}
              </div>
              {bundleDir && <p className="muted path">{bundleDir}</p>}
            </div>
          )}
        </section>
      )}
    </div>
  )
}
