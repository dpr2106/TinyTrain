import { motion } from 'framer-motion'
import {
  AlertTriangle,
  Download,
  FileSpreadsheet,
  FolderOpen,
  LoaderCircle,
  Play,
  ShieldCheck,
  Sparkles,
  X
} from 'lucide-react'
import { useCallback, useEffect, useState, type JSX } from 'react'
import { toast } from 'sonner'

import type {
  DatasetProfile,
  EngineErrorInfo,
  PredictionResultPayload
} from '../../shared/types'

type Json = Record<string, unknown>

interface ProgressState {
  phase: string
  progress: number
  message?: string
}

function friendlyError(info: EngineErrorInfo): string {
  switch (info.kind) {
    case 'dataset.not_found':
      return 'That CSV could not be found. It may have been moved, renamed, or deleted.'
    case 'dataset.parse_error':
      return info.message || 'That CSV could not be parsed.'
    default:
      return info.message
  }
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function previewProbability(entry: Json, label: string): number | null {
  const probabilities = entry['probabilities']
  if (!probabilities || typeof probabilities !== 'object') {
    return null
  }
  return asNumber((probabilities as Record<string, unknown>)[label])
}

function formatCell(value: unknown): string {
  if (value === null || value === undefined) {
    return '—'
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false'
  }
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(4)
  }
  return String(value)
}

export default function PredictPanel(): JSX.Element {
  const [artifactPath, setArtifactPath] = useState<string | null>(null)
  const [datasetPath, setDatasetPath] = useState<string | null>(null)
  const [outputPath, setOutputPath] = useState<string | null>(null)
  const [previewLimit, setPreviewLimit] = useState(20)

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

  const run = useCallback(async (): Promise<void> => {
    if (!artifactPath || !datasetPath) {
      setError('Choose a model bundle and a CSV first.')
      return
    }
    setRunning(true)
    setError(null)
    setResult(null)
    setProgress(null)
    try {
      const response = await window.tinytrain.predict({
        artifactPath,
        datasetPath,
        previewLimit,
        ...(outputPath ? { outputPath } : {})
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
  }, [artifactPath, datasetPath, outputPath, previewLimit])

  const cancel = useCallback(async (): Promise<void> => {
    try {
      await window.tinytrain.cancel()
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const labels = result?.labels ?? []
  const previewRows = (result?.preview ?? []) as Json[]
  const warnings = (result?.warnings ?? []) as DatasetProfile['warnings']
  const canRun = Boolean(artifactPath) && Boolean(datasetPath) && !running

  return (
    <motion.section
      className="card"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.2, 0.8, 0.2, 1] }}
    >
      <div className="card-head">
        <h2>
          <Sparkles size={17} /> Predict
        </h2>
        <span className="head-chip">
          <ShieldCheck size={13} /> verified bundle
        </span>
      </div>

      <p className="muted predict-lede">
        Load an exported bundle and score a CSV in-app. The bundle SHA-256 is verified before any
        rows are read, and distribution drift is reported.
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
          <p className="muted path">{artifactPath ?? 'No bundle selected'}</p>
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
          <p className="muted path">{datasetPath ?? 'No CSV selected'}</p>
        </div>
      </div>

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
          </div>
          <p className="muted path">{outputPath ?? 'Preview only — no file written'}</p>
        </div>
      </div>

      <div className="actions">
        <button
          className="btn btn-primary"
          onClick={() => void run()}
          disabled={!canRun}
        >
          {running ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
          {running ? 'Scoring…' : 'Run prediction'}
        </button>
        {running && (
          <button type="button" className="btn btn-danger" onClick={() => void cancel()}>
            <X size={16} /> Cancel
          </button>
        )}
      </div>

      {progress && (
        <div className="progress-block">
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
        <p className="error">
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
            <div className="preview-scroll predict-scroll">
              <table className="preview-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Prediction</th>
                    {labels.map((label) => (
                      <th key={label}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewRows.map((entry, index) => (
                    <tr key={index}>
                      <td>{index + 1}</td>
                      <td className="predict-prediction">{formatCell(entry['prediction'])}</td>
                      {labels.map((label) => {
                        const value = previewProbability(entry, label)
                        return (
                          <td key={label} className="predict-probability">
                            {value === null ? '—' : `${(value * 100).toFixed(1)}%`}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted">No preview rows were returned.</p>
          )}
        </div>
      )}
    </motion.section>
  )
}
