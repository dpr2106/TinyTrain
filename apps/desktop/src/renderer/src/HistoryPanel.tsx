import { motion } from 'framer-motion'
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Clock,
  Download,
  FolderOpen,
  GitCompareArrows,
  History as HistoryIcon,
  LoaderCircle,
  Play,
  RefreshCw,
  Trash2,
  X,
  Check
} from 'lucide-react'
import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type JSX } from 'react'
import { toast } from 'sonner'

import type {
  HistoryExportOptions,
  HistoryFilters,
  HistoryListResult
} from '../../shared/types'
import CopyButton from './components/CopyButton'
import {
  asNumber,
  formatDate,
  formatDuration,
  formatRelativeTime,
  friendlyError,
  primaryMetric
} from './lib/format'
import {
  artifactPath,
  brier,
  compareSortValues,
  cvMean,
  type HistorySortKey
} from './lib/history'
import { readStorage, writeStorage } from './lib/storage'

type Json = Record<string, unknown>
type SortDir = 'asc' | 'desc'

interface PersistedFilters {
  task: '' | 'classification' | 'regression'
  model: string
  jobId: string
  since: string
  before: string
}

const PAGE_SIZE = 20
const STORAGE_KEY = 'tinytrain.history'
const DEFAULT_FILTERS: PersistedFilters = {
  task: '',
  model: '',
  jobId: '',
  since: '',
  before: ''
}

function text(value: unknown, fallback = '—'): string {
  if (value === null || value === undefined || value === '') {
    return fallback
  }
  return String(value)
}

export default function HistoryPanel({
  onTrainLike,
  onOpenTrain
}: {
  onTrainLike?: (run: Json) => void
  onOpenTrain?: () => void
}): JSX.Element {
  const initial = useMemo(
    () => readStorage<PersistedFilters>(STORAGE_KEY, DEFAULT_FILTERS),
    []
  )
  const [runs, setRuns] = useState<Json[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [loading, setLoading] = useState(false)
  const [deletingId, setDeletingId] = useState<number | null>(null)
  const [confirmingId, setConfirmingId] = useState<number | null>(null)
  const [expandedKey, setExpandedKey] = useState<string | null>(null)
  const [selected, setSelected] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  const [task, setTask] = useState<PersistedFilters['task']>(initial.task)
  const [model, setModel] = useState(initial.model)
  const [jobId, setJobId] = useState(initial.jobId)
  const [since, setSince] = useState(initial.since)
  const [before, setBefore] = useState(initial.before)
  const [sort, setSort] = useState<{ key: HistorySortKey; dir: SortDir }>({
    key: 'createdAt',
    dir: 'desc'
  })

  useEffect(() => {
    writeStorage(STORAGE_KEY, { task, model, jobId, since, before })
  }, [task, model, jobId, since, before])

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

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadRef.current(0)
    }, 350)
    return () => window.clearTimeout(timer)
  }, [task, model, jobId, since, before])

  const clearFilters = useCallback((): void => {
    setTask('')
    setModel('')
    setJobId('')
    setSince('')
    setBefore('')
  }, [])

  const activeFilters = useMemo(() => {
    const chips: Array<{ label: string; clear: () => void }> = []
    if (task) {
      chips.push({ label: `task: ${task}`, clear: () => setTask('') })
    }
    if (model.trim()) {
      chips.push({ label: `model: ${model.trim()}`, clear: () => setModel('') })
    }
    if (jobId.trim()) {
      chips.push({ label: `job: ${jobId.trim()}`, clear: () => setJobId('') })
    }
    if (since) {
      chips.push({ label: `since: ${since}`, clear: () => setSince('') })
    }
    if (before) {
      chips.push({ label: `before: ${before}`, clear: () => setBefore('') })
    }
    return chips
  }, [task, model, jobId, since, before])

  const remove = useCallback(
    async (id: number): Promise<void> => {
      setDeletingId(id)
      setError(null)
      try {
        const response = await window.tinytrain.deleteHistory({ id })
        if (response.ok) {
          toast.success('Run deleted')
          setConfirmingId(null)
          setSelected((current) => current.filter((entry) => entry !== String(id)))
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

  const toggleSort = useCallback((key: HistorySortKey): void => {
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === 'asc' ? 'desc' : 'asc' }
        : { key, dir: key === 'createdAt' ? 'desc' : 'asc' }
    )
  }, [])

  const sortedRuns = useMemo(() => {
    const copy = [...runs]
    copy.sort((left, right) => {
      const result = compareSortValues(left, right, sort.key)
      return sort.dir === 'asc' ? result : -result
    })
    return copy
  }, [runs, sort])

  const start = total === 0 ? 0 : offset + 1
  const end = offset + runs.length
  const hasPrev = offset > 0
  const hasNext = offset + PAGE_SIZE < total

  const compareRuns = useMemo(
    () =>
      selected
        .map((key) => runs.find((run) => String(run['id']) === key))
        .filter((run): run is Json => Boolean(run)),
    [runs, selected]
  )

  const toggleSelected = useCallback((key: string): void => {
    setSelected((current) => {
      if (current.includes(key)) {
        return current.filter((entry) => entry !== key)
      }
      return current.length >= 2 ? [current[1]!, key] : [...current, key]
    })
  }, [])

  const sortIndicator = (key: HistorySortKey): JSX.Element | null => {
    if (sort.key !== key) {
      return null
    }
    return sort.dir === 'asc' ? <ChevronUp size={12} /> : <ChevronDown size={12} />
  }

  return (
    <motion.section
      className="card history-view"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.2, 0.8, 0.2, 1] }}
    >
      <div className="card-head">
        <h2 id="view-heading-history" tabIndex={-1}>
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

      {activeFilters.length > 0 && (
        <div className="filter-chips">
          {activeFilters.map((chip) => (
            <button
              type="button"
              className="filter-chip"
              key={chip.label}
              onClick={chip.clear}
            >
              {chip.label} <X size={12} />
            </button>
          ))}
          <button type="button" className="link-button" onClick={clearFilters}>
            Clear all
          </button>
        </div>
      )}

      <div className="actions history-actions">
        <button type="button" className="btn btn-soft" onClick={() => void load(0)} disabled={loading}>
          {loading ? <LoaderCircle size={16} className="spin" /> : <RefreshCw size={16} />} Refresh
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
        <p className="error" role="alert">
          <X size={14} /> {error}
        </p>
      )}

      {compareRuns.length === 2 && (
        <div className="compare-panel">
          <h3 className="subhead">
            <GitCompareArrows size={14} /> Compare runs
          </h3>
          <div className="preview-scroll">
            <table className="preview-table compare-table">
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col">{text(compareRuns[0]!['modelLabel'])}</th>
                  <th scope="col">{text(compareRuns[1]!['modelLabel'])}</th>
                  <th scope="col">Delta</th>
                </tr>
              </thead>
              <tbody>
                {Array.from(
                  new Set([
                    ...Object.keys((compareRuns[0]!['metrics'] as Json) ?? {}),
                    ...Object.keys((compareRuns[1]!['metrics'] as Json) ?? {})
                  ])
                )
                  .filter((key) => {
                    const left = (compareRuns[0]!['metrics'] as Json)?.[key]
                    return typeof left === 'number' || typeof (compareRuns[1]!['metrics'] as Json)?.[key] === 'number'
                  })
                  .map((key) => {
                    const left = asNumber((compareRuns[0]!['metrics'] as Json)?.[key])
                    const right = asNumber((compareRuns[1]!['metrics'] as Json)?.[key])
                    const delta =
                      left === null || right === null ? null : right - left
                    return (
                      <tr key={key}>
                        <td className="history-model">{key}</td>
                        <td>{left === null ? '—' : left.toFixed(4)}</td>
                        <td>{right === null ? '—' : right.toFixed(4)}</td>
                        <td className={delta === null ? '' : delta >= 0 ? 'delta-up' : 'delta-down'}>
                          {delta === null ? '—' : delta.toFixed(4)}
                        </td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
          <button type="button" className="link-button" onClick={() => setSelected([])}>
            Clear comparison
          </button>
        </div>
      )}

      {runs.length === 0 && !loading ? (
        <div className="empty-state">
          <p className="muted empty-hint">No runs recorded yet. Train a model to build history.</p>
          {onOpenTrain && (
            <button type="button" className="btn btn-soft" onClick={onOpenTrain}>
              <Play size={15} /> Train your first model
            </button>
          )}
        </div>
      ) : loading && runs.length === 0 ? (
        <div className="preview-skeleton history-skeleton" aria-hidden="true">
          {Array.from({ length: 6 }).map((_, row) => (
            <div className="skeleton-row" key={row}>
              {Array.from({ length: 6 }).map((__, cell) => (
                <span className="skeleton-cell" key={cell} />
              ))}
            </div>
          ))}
        </div>
      ) : (
        <div className="preview-scroll history-scroll">
          <table className="preview-table history-table">
            <caption className="sr-only">Training run history</caption>
            <thead>
              <tr>
                <th scope="col" />
                <th scope="col">
                  <button type="button" className="th-sort" onClick={() => toggleSort('createdAt')}>
                    Created {sortIndicator('createdAt')}
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="th-sort" onClick={() => toggleSort('model')}>
                    Model {sortIndicator('model')}
                  </button>
                </th>
                <th scope="col">Task</th>
                <th scope="col">Target</th>
                <th scope="col">
                  <button type="button" className="th-sort" onClick={() => toggleSort('metric')}>
                    Metric {sortIndicator('metric')}
                  </button>
                </th>
                <th scope="col">CV</th>
                <th scope="col">Brier</th>
                <th scope="col">
                  <button type="button" className="th-sort" onClick={() => toggleSort('timing')}>
                    Timing {sortIndicator('timing')}
                  </button>
                </th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {sortedRuns.map((run) => {
                const id = asNumber(run['id'])
                const key = String(id ?? run['jobId'])
                const timing = asNumber(run['timingMs'])
                const globalCv = cvMean(run)
                const globalBrier = brier(run)
                const expanded = expandedKey === key
                const canCompare = id !== null
                return (
                  <Fragment key={key}>
                    <tr className={expanded ? 'is-expanded' : ''}>
                      <td>
                        {canCompare && (
                          <input
                            type="checkbox"
                            aria-label="Select run for comparison"
                            checked={selected.includes(key)}
                            onChange={() => toggleSelected(key)}
                          />
                        )}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="detail-toggle"
                          onClick={() => setExpandedKey(expanded ? null : key)}
                          aria-expanded={expanded}
                        >
                          <span title={formatDate(run['createdAt'])}>
                            {formatRelativeTime(run['createdAt'])}
                          </span>
                          {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                        </button>
                      </td>
                      <td className="history-model">
                        {text(run['modelLabel'] ?? run['model'])}
                      </td>
                      <td>{text(run['task'])}</td>
                      <td>{text(run['target'])}</td>
                      <td className="history-metric">{primaryMetric(run)}</td>
                      <td>{globalCv === null ? '—' : globalCv.toFixed(3)}</td>
                      <td>{globalBrier === null ? '—' : globalBrier.toFixed(3)}</td>
                      <td>{formatDuration(timing)}</td>
                      <td className="history-row-actions">
                        {artifactPath(run) && (
                          <button
                            type="button"
                            className="icon-button"
                            title="Open artifact folder"
                            onClick={() =>
                              void window.tinytrain.showItemInFolder(artifactPath(run) as string)
                            }
                          >
                            <FolderOpen size={14} />
                          </button>
                        )}
                        {onTrainLike && (
                          <button
                            type="button"
                            className="icon-button"
                            title="Train like this"
                            onClick={() => onTrainLike(run)}
                          >
                            <RefreshCw size={14} />
                          </button>
                        )}
                        {id !== null &&
                          (confirmingId === id ? (
                            <>
                              <button
                                type="button"
                                className="icon-button is-danger"
                                title="Confirm delete"
                                onClick={() => void remove(id)}
                                disabled={deletingId === id}
                              >
                                {deletingId === id ? (
                                  <LoaderCircle size={14} className="spin" />
                                ) : (
                                  <Check size={14} />
                                )}
                              </button>
                              <button
                                type="button"
                                className="icon-button"
                                title="Cancel delete"
                                onClick={() => setConfirmingId(null)}
                              >
                                <X size={14} />
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              className="icon-button"
                              title="Delete run"
                              onClick={() => setConfirmingId(id)}
                            >
                              <Trash2 size={14} />
                            </button>
                          ))}
                      </td>
                    </tr>
                    {expanded && (
                      <tr className="detail-row">
                        <td colSpan={10}>
                          <div className="run-detail">
                            <div className="diag-grid">
                              <div className="diag-item">
                                <span className="diag-label">Job</span>
                                <strong className="diag-value">
                                  {text(run['jobId'])}
                                  {typeof run['jobId'] === 'string' && (
                                    <CopyButton value={String(run['jobId'])} label="job id" />
                                  )}
                                </strong>
                              </div>
                              <div className="diag-item">
                                <span className="diag-label">Seed</span>
                                <strong className="diag-value">{text(run['seed'])}</strong>
                              </div>
                              <div className="diag-item">
                                <span className="diag-label">Test size</span>
                                <strong className="diag-value">
                                  {run['testSize'] === null || run['testSize'] === undefined
                                    ? '—'
                                    : `${(Number(run['testSize']) * 100).toFixed(0)}%`}
                                </strong>
                              </div>
                              <div className="diag-item">
                                <span className="diag-label">Timing</span>
                                <strong className="diag-value">{formatDuration(timing)}</strong>
                              </div>
                            </div>
                            {artifactPath(run) && (
                              <div className="path-row">
                                <span className="muted path">{artifactPath(run)}</span>
                                <CopyButton
                                  value={artifactPath(run) as string}
                                  label="bundle path"
                                />
                              </div>
                            )}
                            <div className="detail-metrics">
                              {Object.entries((run['metrics'] as Json) ?? {})
                                .filter(([, value]) => typeof value === 'number')
                                .map(([name, value]) => (
                                  <span className="summary-chip" key={name}>
                                    {name} <strong>{Number(value).toFixed(4)}</strong>
                                  </span>
                                ))}
                            </div>
                            {Boolean(run['crossValidation']) && (
                              <p className="muted">
                                CV mean {text((run['crossValidation'] as Json)['mean'])} · std{' '}
                                {text((run['crossValidation'] as Json)['std'])}
                              </p>
                            )}
                            {Boolean(run['tuning']) && (
                              <pre className="diag-params">
                                {JSON.stringify((run['tuning'] as Json)['bestParams'], null, 2)}
                              </pre>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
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

