import { motion } from 'framer-motion'
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  History as HistoryIcon,
  LoaderCircle,
  RefreshCw,
  Trash2,
  X
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type JSX } from 'react'
import { toast } from 'sonner'

import type {
  EngineErrorInfo,
  HistoryExportOptions,
  HistoryFilters,
  HistoryListResult
} from '../../shared/types'

type Json = Record<string, unknown>

const PAGE_SIZE = 20

function friendlyError(info: EngineErrorInfo): string {
  return info.message
}

function text(value: unknown, fallback = '—'): string {
  if (value === null || value === undefined || value === '') {
    return fallback
  }
  return String(value)
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function primaryMetric(run: Json): string {
  const metrics = run['metrics']
  if (!metrics || typeof metrics !== 'object') {
    return '—'
  }
  const entries = metrics as Record<string, unknown>
  if (run['task'] === 'regression') {
    const r2 = asNumber(entries['r2'])
    return r2 === null ? '—' : `R² ${r2.toFixed(3)}`
  }
  const accuracy = asNumber(entries['accuracy'])
  return accuracy === null ? '—' : `${(accuracy * 100).toFixed(1)}%`
}

function formatDate(value: unknown): string {
  if (typeof value !== 'string') {
    return '—'
  }
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString()
}

export default function HistoryPanel(): JSX.Element {
  const [runs, setRuns] = useState<Json[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [loading, setLoading] = useState(false)
  const [deletingId, setDeletingId] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const [task, setTask] = useState<'' | 'classification' | 'regression'>('')
  const [model, setModel] = useState('')
  const [jobId, setJobId] = useState('')
  const [since, setSince] = useState('')
  const [before, setBefore] = useState('')

  const filters = useCallback((): HistoryFilters => {
    const next: HistoryFilters = {}
    if (task) {
      next.task = task
    }
    if (model.trim()) {
      next.model = model.trim()
    }
    if (jobId.trim()) {
      next.jobId = jobId.trim()
    }
    if (since) {
      next.since = since
    }
    if (before) {
      next.before = before
    }
    return next
  }, [task, model, jobId, since, before])

  const load = useCallback(
    async (nextOffset: number): Promise<void> => {
      setLoading(true)
      setError(null)
      try {
        const response = await window.tinytrain.listHistory({
          ...filters(),
          limit: PAGE_SIZE,
          offset: nextOffset
        })
        if (response.ok) {
          const result: HistoryListResult = response.result
          setRuns(result.runs as Json[])
          setTotal(result.total)
          setOffset(nextOffset)
        } else {
          setError(friendlyError(response.error))
        }
      } catch (err) {
        setError(String(err))
      } finally {
        setLoading(false)
      }
    },
    [filters]
  )

  const loadRef = useRef(load)
  useEffect(() => {
    loadRef.current = load
  }, [load])

  useEffect(() => {
    void loadRef.current(0)
  }, [])

  const applyFilters = useCallback((): void => {
    void load(0)
  }, [load])

  const clearFilters = useCallback((): void => {
    setTask('')
    setModel('')
    setJobId('')
    setSince('')
    setBefore('')
  }, [])

  const remove = useCallback(
    async (id: number): Promise<void> => {
      setDeletingId(id)
      setError(null)
      try {
        const response = await window.tinytrain.deleteHistory({ id })
        if (response.ok) {
          toast.success('Run deleted')
          void load(offset)
        } else {
          const message = friendlyError(response.error)
          setError(message)
          toast.error('Delete failed', { description: message })
        }
      } catch (err) {
        setError(String(err))
      } finally {
        setDeletingId(null)
      }
    },
    [load, offset]
  )

  const exportRuns = useCallback(
    async (format: 'json' | 'csv'): Promise<void> => {
      try {
        const choice = await window.tinytrain.chooseSave({
          title: `Export history as ${format.toUpperCase()}`,
          defaultPath: `tinytrain-history.${format}`,
          filters: [{ name: format.toUpperCase(), extensions: [format] }]
        })
        if (choice.canceled || !choice.path) {
          return
        }
        const options: HistoryExportOptions = {
          path: choice.path,
          format,
          ...filters()
        }
        const response = await window.tinytrain.exportHistory(options)
        if (response.ok) {
          toast.success('History exported', {
            description: `${response.result.count} runs → ${response.result.path}`
          })
        } else {
          const message = friendlyError(response.error)
          setError(message)
          toast.error('Export failed', { description: message })
        }
      } catch (err) {
        setError(String(err))
      }
    },
    [filters]
  )

  const start = total === 0 ? 0 : offset + 1
  const end = offset + runs.length
  const hasPrev = offset > 0
  const hasNext = offset + PAGE_SIZE < total

  return (
    <motion.section
      className="card"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.2, 0.8, 0.2, 1] }}
    >
      <div className="card-head">
        <h2>
          <HistoryIcon size={17} /> Run history
        </h2>
        <span className="head-chip">
          <Clock size={13} /> {total} runs
        </span>
      </div>

      <div className="history-filters">
        <div className="field">
          <span className="field-label">Task</span>
          <select
            className="text-input"
            value={task}
            onChange={(event) =>
              setTask(event.target.value as '' | 'classification' | 'regression')
            }
          >
            <option value="">Any</option>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>
        </div>
        <div className="field">
          <span className="field-label">Model</span>
          <input
            className="text-input"
            type="text"
            placeholder="e.g. logistic_regression"
            value={model}
            onChange={(event) => setModel(event.target.value)}
          />
        </div>
        <div className="field">
          <span className="field-label">Job id</span>
          <input
            className="text-input"
            type="text"
            placeholder="job-…"
            value={jobId}
            onChange={(event) => setJobId(event.target.value)}
          />
        </div>
        <div className="field">
          <span className="field-label">Since</span>
          <input
            className="text-input"
            type="date"
            value={since}
            onChange={(event) => setSince(event.target.value)}
          />
        </div>
        <div className="field">
          <span className="field-label">Before</span>
          <input
            className="text-input"
            type="date"
            value={before}
            onChange={(event) => setBefore(event.target.value)}
          />
        </div>
      </div>

      <div className="actions history-actions">
        <button type="button" className="btn btn-soft" onClick={applyFilters} disabled={loading}>
          {loading ? <LoaderCircle size={16} className="spin" /> : <RefreshCw size={16} />} Apply
        </button>
        <button type="button" className="btn btn-ghost" onClick={clearFilters} disabled={loading}>
          Clear
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => void exportRuns('json')}
          disabled={total === 0}
        >
          <Download size={16} /> Export JSON
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => void exportRuns('csv')}
          disabled={total === 0}
        >
          <Download size={16} /> Export CSV
        </button>
      </div>

      {error && (
        <p className="error">
          <X size={14} /> {error}
        </p>
      )}

      {runs.length === 0 && !loading ? (
        <p className="muted empty-hint">No runs recorded yet. Train a model to build history.</p>
      ) : (
        <div className="preview-scroll history-scroll">
          <table className="preview-table history-table">
            <thead>
              <tr>
                <th>Created</th>
                <th>Model</th>
                <th>Task</th>
                <th>Target</th>
                <th>Metric</th>
                <th>Timing</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => {
                const id = asNumber(run['id'])
                const timing = asNumber(run['timingMs'])
                return (
                  <tr key={id ?? String(run['jobId'])}>
                    <td>{formatDate(run['createdAt'])}</td>
                    <td className="history-model">
                      {text(run['modelLabel'] ?? run['model'])}
                    </td>
                    <td>{text(run['task'])}</td>
                    <td>{text(run['target'])}</td>
                    <td className="history-metric">{primaryMetric(run)}</td>
                    <td>{timing === null ? '—' : `${timing} ms`}</td>
                    <td className="history-row-actions">
                      {id !== null && (
                        <button
                          type="button"
                          className="icon-button"
                          title="Delete run"
                          onClick={() => void remove(id)}
                          disabled={deletingId === id}
                        >
                          {deletingId === id ? (
                            <LoaderCircle size={14} className="spin" />
                          ) : (
                            <Trash2 size={14} />
                          )}
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      <div className="history-pager">
        <span className="muted">
          {total === 0 ? '0 runs' : `Showing ${start}–${end} of ${total}`}
        </span>
        <div className="actions">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => void load(Math.max(0, offset - PAGE_SIZE))}
            disabled={!hasPrev || loading}
          >
            <ChevronLeft size={16} /> Previous
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => void load(offset + PAGE_SIZE)}
            disabled={!hasNext || loading}
          >
            Next <ChevronRight size={16} />
          </button>
        </div>
      </div>
    </motion.section>
  )
}
