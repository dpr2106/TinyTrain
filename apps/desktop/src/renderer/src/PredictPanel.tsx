import { motion } from 'framer-motion'
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Download,
  FileSpreadsheet,
  FolderOpen,
  LoaderCircle,
  Play,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  X
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState, type JSX } from 'react'
import { toast } from 'sonner'

import type {
  BundleManifest,
  ColumnOverride,
  DatasetProfile,
  PredictionResultPayload
} from '../../shared/types'
import CopyButton from './components/CopyButton'
import { asNumber, formatCell, friendlyError } from './lib/format'
import { readStorage, writeStorage } from './lib/storage'

type Json = Record<string, unknown>

interface ProgressState {
  phase: string
  progress: number
  message?: string
}

interface PersistedPredictState {
  artifactPath: string | null
  datasetPath: string | null
  outputPath: string | null
  previewLimit: number
  overrides: Record<string, ColumnOverride>
}

const STORAGE_KEY = 'tinytrain.predict'
const DEFAULT_STATE: PersistedPredictState = {
  artifactPath: null,
  datasetPath: null,
  outputPath: null,
  previewLimit: 20,
  overrides: {}
}

function previewProbability(entry: Json, label: string): number | null {
  const probabilities = entry['probabilities']
  if (!probabilities || typeof probabilities !== 'object') {
    return null
  }
  return asNumber((probabilities as Record<string, unknown>)[label])
}

function predictedConfidence(entry: Json): number | null {
  const prediction = entry['prediction']
  if (prediction === null || prediction === undefined) {
    return null
  }
  return previewProbability(entry, String(prediction))
}

export default function PredictPanel({
  initialBundle,
  engineReady = true
}: {
  initialBundle?: { path: string; token: number } | null
  engineReady?: boolean
}): JSX.Element {
  const initial = useMemo(
    () => ({ ...DEFAULT_STATE, ...readStorage<PersistedPredictState>(STORAGE_KEY, DEFAULT_STATE) }),
    []
  )
  const [artifactPath, setArtifactPath] = useState<string | null>(initial.artifactPath)
  const [datasetPath, setDatasetPath] = useState<string | null>(initial.datasetPath)
  const [outputPath, setOutputPath] = useState<string | null>(initial.outputPath)
  const [previewLimit, setPreviewLimit] = useState(initial.previewLimit)
  const [overrides, setOverrides] = useState<Record<string, ColumnOverride>>(initial.overrides)
  const [manifest, setManifest] = useState<BundleManifest | null>(null)
  const [csvProfile, setCsvProfile] = useState<DatasetProfile | null>(null)

  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResultPayload | null>(null)
  const [progress, setProgress] = useState<ProgressState | null>(null)

  useEffect(() => {
    const off = window.tinytrain.onEvent((value) => {
      const event = value as { method: string; params: ProgressState }
      if (event.method === 'prediction.progress') {
        setProgress(event.params)
      }
    })
    return off
  }, [])

  useEffect(() => {
    writeStorage(STORAGE_KEY, {
      artifactPath,
      datasetPath,
      outputPath,
      previewLimit,
      overrides
    })
  }, [artifactPath, datasetPath, outputPath, previewLimit, overrides])

  useEffect(() => {
    if (!artifactPath) {
      setManifest(null)
      return
    }
    let cancelled = false
    void window.tinytrain
      .readBundleManifest(artifactPath)
      .then((response) => {
        if (cancelled) {
          return
        }
        if (response.ok) {
          setManifest(response.manifest)
        } else {
          setManifest(null)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setManifest(null)
        }
      })
    return () => {
      cancelled = true
    }
  }, [artifactPath])

  useEffect(() => {
    if (initialBundle?.token) {
      setArtifactPath(initialBundle.path)
      setResult(null)
      setError(null)
    }
  }, [initialBundle])

  useEffect(() => {
    if (!datasetPath) {
      setCsvProfile(null)
      return
    }
    let cancelled = false
    void window.tinytrain
      .inspectDataset({ path: datasetPath })
      .then((response) => {
        if (cancelled) {
          return
        }
        setCsvProfile(response.ok ? response.profile : null)
      })
      .catch(() => {
        if (!cancelled) {
          setCsvProfile(null)
        }
      })
    return () => {
      cancelled = true
    }
  }, [datasetPath])

  const chooseBundle = useCallback(async (): Promise<void> => {
    try {
      const choice = await window.tinytrain.chooseBundle()
      if (choice.canceled || !choice.path) {
        return
      }
      setArtifactPath(choice.path)
      setResult(null)
      setError(null)
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const chooseCsv = useCallback(async (): Promise<void> => {
    try {
      const choice = await window.tinytrain.chooseCsv()
      if (choice.canceled || !choice.path) {
        return
      }
      setDatasetPath(choice.path)
      setResult(null)
      setError(null)
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const chooseOutput = useCallback(async (): Promise<void> => {
    try {
      const choice = await window.tinytrain.chooseSave({
        title: 'Save predictions CSV',
        defaultPath: 'predictions.csv',
        filters: [{ name: 'CSV', extensions: ['csv'] }]
      })
      if (choice.canceled || !choice.path) {
        return
      }
      setOutputPath(choice.path)
    } catch (err) {
      setError(String(err))
    }
  }, [])

  useEffect(() => {
    const unsubscribe = window.tinytrain.onFileDropped((path) => {
      setDatasetPath(path)
      setResult(null)
      setError(null)
    })
    return unsubscribe
  }, [])

  const requiredFeatures = useMemo(
    () => manifest?.featureColumns ?? [],
    [manifest]
  )
  const effectiveCsvColumns = useMemo(() => {
    if (!csvProfile) {
      return null
    }
    return csvProfile.columns.map((column) => overrides[column.name]?.rename ?? column.name)
  }, [csvProfile, overrides])
  const missingFeatures = useMemo(
    () =>
      effectiveCsvColumns === null
        ? []
        : requiredFeatures.filter((feature) => !effectiveCsvColumns.includes(feature)),
    [effectiveCsvColumns, requiredFeatures]
  )
  const extraColumns = useMemo(
    () =>
      effectiveCsvColumns === null
        ? []
        : effectiveCsvColumns.filter((column) => !requiredFeatures.includes(column)),
    [effectiveCsvColumns, requiredFeatures]
  )

  const updateOverride = useCallback(
    (name: string, patch: { rename?: string; type?: 'auto' | ColumnOverride['type'] }): void => {
      setOverrides((current) => {
        const next: ColumnOverride = { ...(current[name] ?? {}) }
        if (patch.rename !== undefined) {
          if (patch.rename.trim()) {
            next.rename = patch.rename.trim()
          } else {
            delete next.rename
          }
        }
        if (patch.type !== undefined) {
          if (patch.type === 'auto') {
            delete next.type
          } else {
            next.type = patch.type
          }
        }
        const copy: Record<string, ColumnOverride> = { ...current }
        if (next.rename || next.type) {
          copy[name] = next
        } else {
          delete copy[name]
        }
        return copy
      })
    },
    []
  )

  const run = useCallback(
    async (limitOverride?: number): Promise<void> => {
      if (!artifactPath || !datasetPath) {
        setError('Choose a model bundle and a CSV first.')
        return
      }
      if (missingFeatures.length > 0) {
        setError(`Missing required feature columns: ${missingFeatures.join(', ')}`)
        return
      }
      const limit = limitOverride ?? previewLimit
      setRunning(true)
      setError(null)
      setResult(null)
      setProgress(null)
      try {
        const response = await window.tinytrain.predict({
          artifactPath,
          datasetPath,
          previewLimit: limit,
          ...(outputPath ? { outputPath } : {}),
          ...(Object.keys(overrides).length > 0 ? { columns: overrides } : {})
        })
        if (response.ok) {
          setResult(response.result)
          toast.success('Prediction complete', {
            description: `${response.result.rows.toLocaleString()} rows scored`
          })
        } else {
          const message = friendlyError(response.error)
          setError(message)
          toast.error('Prediction failed', { description: message })
        }
      } catch (err) {
        const message = String(err)
        setError(message)
        toast.error('Prediction failed', { description: message })
      } finally {
        setRunning(false)
        setProgress(null)
      }
    },
    [artifactPath, datasetPath, missingFeatures, outputPath, overrides, previewLimit]
  )

  const cancel = useCallback(async (): Promise<void> => {
    try {
      await window.tinytrain.cancel()
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const labels = result?.labels ?? manifest?.labels ?? []
  const previewRows = (result?.preview ?? []) as Json[]
  const warnings = (result?.warnings ?? []) as DatasetProfile['warnings']
  const canRun =
    engineReady &&
    Boolean(artifactPath) &&
    Boolean(datasetPath) &&
    !running &&
    missingFeatures.length === 0
  const classified = result?.task === 'classification' || manifest?.task === 'classification'
  const coverage = result
    ? `${previewRows.length} of ${result.rows.toLocaleString()} rows`
    : null

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && canRun) {
        event.preventDefault()
        void run()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [canRun, run])

  return (
    <motion.section
      className="card predict-view"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.2, 0.8, 0.2, 1] }}
    >
      <div className="card-head">
        <h2 id="view-heading-predict" tabIndex={-1}>
          <Sparkles size={17} /> Predict
        </h2>
        <span className="head-chip">
          <ShieldCheck size={13} /> verified bundle
        </span>
      </div>

      <p className="muted predict-lede">
        Load an exported bundle and score a CSV in-app. The bundle SHA-256 is verified before any
        rows are read, and distribution drift is reported. Drop a CSV anywhere on this window.
      </p>

      <div className="config-grid">
        <div className="field">
          <span className="field-label">Model bundle</span>
          <button
            type="button"
            className="btn btn-ghost pick-button"
            onClick={() => void chooseBundle()}
            disabled={running}
          >
            <FolderOpen size={16} /> {artifactPath ? 'Change bundle' : 'Choose bundle'}
          </button>
          <div className="path-row">
            <p className="muted path">{artifactPath ?? 'No bundle selected'}</p>
            {artifactPath && <CopyButton value={artifactPath} label="bundle path" />}
          </div>
        </div>
        <div className="field">
          <span className="field-label">Dataset CSV</span>
          <button
            type="button"
            className="btn btn-ghost pick-button"
            onClick={() => void chooseCsv()}
            disabled={running}
          >
            <FileSpreadsheet size={16} /> {datasetPath ? 'Change CSV' : 'Choose CSV'}
          </button>
          <div className="path-row">
            <p className="muted path">{datasetPath ?? 'No CSV selected'}</p>
            {datasetPath && <CopyButton value={datasetPath} label="CSV path" />}
          </div>
        </div>
      </div>

      {manifest && (
        <div className="bundle-meta" aria-label="Bundle metadata">
          <div className="bundle-meta-head">
            <h3 className="subhead">
              <ShieldCheck size={14} /> Loaded bundle
            </h3>
            {manifest.bundleSha256 && (
              <CopyButton value={manifest.bundleSha256} label="SHA-256" />
            )}
          </div>
          <div className="diag-grid">
            <div className="diag-item">
              <span className="diag-label">Task</span>
              <strong className="diag-value">{manifest.task ?? '—'}</strong>
            </div>
            <div className="diag-item">
              <span className="diag-label">Target</span>
              <strong className="diag-value">{manifest.target ?? '—'}</strong>
            </div>
            <div className="diag-item">
              <span className="diag-label">Model</span>
              <strong className="diag-value">
                {manifest.modelLabel ?? manifest.model ?? '—'}
              </strong>
            </div>
            <div className="diag-item">
              <span className="diag-label">Seed</span>
              <strong className="diag-value">{manifest.seed ?? '—'}</strong>
            </div>
            <div className="diag-item">
              <span className="diag-label">Features</span>
              <strong className="diag-value">{requiredFeatures.length}</strong>
            </div>
            <div className="diag-item">
              <span className="diag-label">Classes</span>
              <strong className="diag-value">{labels.length || '—'}</strong>
            </div>
          </div>
          {requiredFeatures.length > 0 && (
            <p className="muted bundle-features">Features: {requiredFeatures.join(', ')}</p>
          )}
        </div>
      )}

      {(missingFeatures.length > 0 || extraColumns.length > 0) && (
        <div className="warnings preflight" role="status">
          <h3 className="subhead">
            <AlertTriangle size={14} /> Preflight
          </h3>
          <ul className="warning-list">
            {missingFeatures.length > 0 && (
              <li className="is-warning">
                Missing required feature columns: {missingFeatures.join(', ')}
              </li>
            )}
            {extraColumns.length > 0 && (
              <li className="is-info">
                Extra columns will be ignored: {extraColumns.join(', ')}
              </li>
            )}
          </ul>
        </div>
      )}

      {csvProfile && (
        <div className="override-section">
          <h3 className="subhead">
            <FileSpreadsheet size={14} /> Column overrides
          </h3>
          <p className="hint">Rename or force a type before scoring. Optional.</p>
          <div className="override-list">
            {csvProfile.columns.map((column) => {
              const override = overrides[column.name]
              return (
                <div className="override-row" key={column.name}>
                  <span className="override-name" title={column.name}>
                    <span className={`type-dot ${column.numeric ? 'num' : 'cat'}`} />
                    {column.name}
                  </span>
                  <input
                    className="text-input override-rename"
                    type="text"
                    placeholder="rename…"
                    value={override?.rename ?? ''}
                    onChange={(event) =>
                      updateOverride(column.name, { rename: event.target.value })
                    }
                    disabled={running}
                  />
                  <select
                    className="text-input override-type"
                    value={override?.type ?? 'auto'}
                    onChange={(event) =>
                      updateOverride(column.name, {
                        type: event.target.value as 'auto' | ColumnOverride['type']
                      })
                    }
                    disabled={running}
                  >
                    <option value="auto">Auto</option>
                    <option value="numeric">Numeric</option>
                    <option value="categorical">Categorical</option>
                    <option value="ignore">Ignore</option>
                  </select>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div className="config-grid">
        <div className="field">
          <span className="field-label">Preview rows</span>
          <input
            className="text-input"
            type="number"
            min={1}
            max={1000}
            value={previewLimit}
            onChange={(event) => setPreviewLimit(Number(event.target.value) || 1)}
            disabled={running}
          />
        </div>
        <div className="field">
          <span className="field-label">Predictions CSV (optional)</span>
          <div className="export-row">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => void chooseOutput()}
              disabled={running}
            >
              <Download size={16} /> {outputPath ? 'Change output' : 'Save to file'}
            </button>
            {outputPath && (
              <button
                type="button"
                className="link-button"
                onClick={() => setOutputPath(null)}
                disabled={running}
              >
                Clear
              </button>
            )}
            {result?.outputPath && (
              <button
                type="button"
                className="link-button"
                onClick={() => void window.tinytrain.openPath(String(result.outputPath))}
              >
                Open file
              </button>
            )}
            {result?.outputPath && (
              <button
                type="button"
                className="link-button"
                onClick={() =>
                  void window.tinytrain.showItemInFolder(String(result.outputPath))
                }
              >
                Open folder
              </button>
            )}
          </div>
          <p className="muted path">{outputPath ?? 'Preview only — no file written'}</p>
        </div>
      </div>

      <div className="actions">
        <button className="btn btn-primary" onClick={() => void run()} disabled={!canRun}>
          {running ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
          {running ? 'Scoring…' : 'Run prediction'}
        </button>
        {running && (
          <button type="button" className="btn btn-danger" onClick={() => void cancel()}>
            <X size={16} /> Cancel
          </button>
        )}
        <span className="muted shortcut-hint">
          <Check size={13} /> Ctrl/⌘ + Enter to run
        </span>
      </div>

      {progress && (
        <div className="progress-block" aria-live="polite">
          <div className="progress-head">
            <span className="progress-phase">{progress.phase}</span>
            <span className="progress-pct">
              {Math.round(Math.max(0, Math.min(1, progress.progress)) * 100)}%
            </span>
          </div>
          <div className="progress active" aria-label="prediction progress">
            <motion.div
              className="bar"
              animate={{ width: `${Math.round(Math.max(0, Math.min(1, progress.progress)) * 100)}%` }}
              transition={{ type: 'spring', stiffness: 120, damping: 20 }}
            />
          </div>
          <p className="progress-msg">{progress.message}</p>
        </div>
      )}

      {error && (
        <p className="error" role="alert">
          <X size={14} /> {error}
        </p>
      )}

      {warnings && warnings.length > 0 && (
        <div className="warnings">
          <h3 className="subhead">
            <AlertTriangle size={14} /> {warnings.length} drift warning
            {warnings.length === 1 ? '' : 's'}
          </h3>
          <ul className="warning-list">
            {warnings.map((warning, index) => (
              <li key={`${warning.code}-${warning.column ?? index}`} className={`is-${warning.severity}`}>
                {warning.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {result && (
        <div className="predict-result">
          <div className="result-meta">
            {result.task} · target {result.target ?? '—'} · {result.rows.toLocaleString()} rows ·{' '}
            {result.featureColumns.length} features
            {result.outputPath ? ` · saved to ${result.outputPath}` : ''}
          </div>
          {previewRows.length > 0 ? (
            <>
              <div className="preview-scroll predict-scroll">
                <table className="preview-table">
                  <caption className="sr-only">
                    Prediction preview, {coverage}
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">#</th>
                      <th scope="col">Prediction</th>
                      {classified && <th scope="col">Confidence</th>}
                      {labels.map((label) => (
                        <th key={label} scope="col">
                          {label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {previewRows.map((entry, index) => {
                      const confidence = predictedConfidence(entry)
                      return (
                        <tr key={index}>
                          <td>{index + 1}</td>
                          <td className="predict-prediction">{formatCell(entry['prediction'])}</td>
                          {classified && (
                            <td className="predict-confidence">
                              {confidence === null ? (
                                '—'
                              ) : (
                                <span className="prob-cell">
                                  <span className="prob-bar" aria-hidden="true">
                                    <span style={{ width: `${confidence * 100}%` }} />
                                  </span>
                                  <span>{(confidence * 100).toFixed(1)}%</span>
                                </span>
                              )}
                            </td>
                          )}
                          {labels.map((label) => {
                            const value = previewProbability(entry, label)
                            return (
                              <td key={label} className="predict-probability">
                                {value === null ? '—' : `${(value * 100).toFixed(1)}%`}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <div className="history-pager">
                <span className="muted">Showing {coverage}</span>
                {result.truncated && (
                  <button
                    type="button"
                    className="btn btn-ghost"
                    disabled={running || previewLimit >= 1000}
                    onClick={() => {
                      const next = Math.min(1000, previewLimit + 20)
                      setPreviewLimit(next)
                      void run(next)
                    }}
                  >
                    <ChevronDown size={16} /> Show more
                  </button>
                )}
              </div>
            </>
          ) : (
            <p className="muted">No preview rows were returned.</p>
          )}
        </div>
      )}

      {!result && running && (
        <div className="preview-skeleton" aria-hidden="true">
          {Array.from({ length: 5 }).map((_, row) => (
            <div className="skeleton-row" key={row}>
              {Array.from({ length: 4 }).map((__, cell) => (
                <span className="skeleton-cell" key={cell} />
              ))}
            </div>
          ))}
        </div>
      )}

      {!artifactPath && (
        <p className="muted empty-hint">
          <UploadCloud size={14} /> Drop a bundle folder or CSV file here, or use the pickers above.
        </p>
      )}
    </motion.section>
  )
}
