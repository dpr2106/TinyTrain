import {
  AnimatePresence,
  MotionConfig,
  motion,
  useReducedMotion,
  type Variants
} from 'framer-motion'
import {
  ChartColumn,
  Check,
  CircleCheck,
  CircleX,
  Cpu,
  Database,
  EyeOff,
  FileSpreadsheet,
  FileText,
  FolderDown,
  FolderOpen,
  Info,
  Layers,
  LoaderCircle,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Table2,
  Target,
  Trophy,
  X
} from 'lucide-react'
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type PointerEvent as ReactPointerEvent
} from 'react'

import type {
  DatasetPreview,
  DatasetProfile,
  EngineErrorInfo,
  PreviewCell,
  Task
} from '../../shared/types'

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

const PREVIEW_ROWS = 12
const EASE: [number, number, number, number] = [0.2, 0.8, 0.2, 1]

const heroContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.09, delayChildren: 0.05 } }
}

const heroItem: Variants = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { duration: 0.55, ease: EASE } }
}

const statsContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } }
}

const statsItem: Variants = {
  hidden: { opacity: 0, y: 10, scale: 0.98 },
  show: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { type: 'spring', stiffness: 300, damping: 26 }
  }
}

const metricsContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.06, delayChildren: 0.1 } }
}

const metricsItem: Variants = {
  hidden: { opacity: 0, y: 12, scale: 0.96 },
  show: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { type: 'spring', stiffness: 260, damping: 22 }
  }
}

function prettyModel(id: string): string {
  return id
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}

function useCountUp(value: number | null, duration = 700): number | null {
  const [display, setDisplay] = useState<number | null>(value === null ? null : 0)

  useEffect(() => {
    if (value === null || !Number.isFinite(value)) {
      setDisplay(value)
      return
    }
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setDisplay(value)
      return
    }
    const started = performance.now()
    let frame = 0
    const tick = (now: number): void => {
      const progress = Math.min(1, (now - started) / duration)
      const eased = 1 - Math.pow(1 - progress, 3)
      setDisplay(value * eased)
      if (progress < 1) {
        frame = requestAnimationFrame(tick)
      }
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [value, duration])

  return display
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
  const numeric = typeof value === 'number' && Number.isFinite(value) ? value : null
  const animated = useCountUp(numeric)
  let display = '—'
  if (animated !== null) {
    display = percent ? `${(animated * 100).toFixed(1)}%` : animated.toFixed(3)
  } else if (typeof value === 'string') {
    display = value
  }
  return (
    <motion.div className="metric" variants={metricsItem}>
      <span>{label}</span>
      <strong>{display}</strong>
    </motion.div>
  )
}

function Stat({ label, value }: { label: string; value: string | number }): JSX.Element {
  const numeric = typeof value === 'number' && Number.isFinite(value) ? value : null
  const animated = useCountUp(numeric, 650)
  const display =
    numeric !== null ? Math.round(animated ?? numeric).toLocaleString() : value
  return (
    <motion.div className="stat" variants={statsItem}>
      <span>{label}</span>
      <strong>{display}</strong>
    </motion.div>
  )
}

function PreviewSkeleton({ columns }: { columns: number }): JSX.Element {
  return (
    <div className="preview-skeleton" aria-hidden="true">
      {Array.from({ length: 7 }).map((_, row) => (
        <div className="skeleton-row" key={row}>
          {Array.from({ length: Math.max(columns, 4) }).map((__, cell) => (
            <span
              className="skeleton-cell"
              key={cell}
              style={{
                width: `${52 + ((row + cell) % 4) * 16}px`,
                animationDelay: `${row * 90}ms`
              }}
            />
          ))}
        </div>
      ))}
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

function formatCell(value: PreviewCell | undefined): string {
  if (value === null || value === undefined) {
    return '—'
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false'
  }
  return String(value)
}

function friendlyError(info: EngineErrorInfo): string {
  switch (info.kind) {
    case 'dataset.not_found':
      return 'That file could not be found. It may have been moved, renamed, or deleted.'
    case 'dataset.empty':
      return 'That file has no rows to train on.'
    case 'dataset.parse_error':
      return info.message || 'That file could not be parsed as a CSV.'
    case 'model.incompatible':
      return 'That model does not support the selected task. Choose a different model or task.'
    case 'training.insufficient_data':
      return info.message || 'There is not enough usable data to train this model.'
    case 'training.cancelled':
      return 'Training was cancelled.'
    default:
      return info.message
  }
}

export default function App(): JSX.Element {
  const reduceMotion = useReducedMotion()
  const [status, setStatus] = useState<Json | null>(null)
  const [handshake, setHandshake] = useState<Json | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState('')
  const [task, setTask] = useState<Task>('auto')

  const [datasetPath, setDatasetPath] = useState<string | null>(null)
  const [profile, setProfile] = useState<DatasetProfile | null>(null)
  const [preview, setPreview] = useState<DatasetPreview | null>(null)
  const [target, setTarget] = useState('')
  const [excluded, setExcluded] = useState<string[]>([])
  const [inspecting, setInspecting] = useState(false)
  const [previewing, setPreviewing] = useState(false)

  const [exportEnabled, setExportEnabled] = useState(false)
  const [exportDir, setExportDir] = useState<string | null>(null)

  const [progress, setProgress] = useState<ProgressState | null>(null)
  const [result, setResult] = useState<Json | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  const appRef = useRef<HTMLDivElement>(null)
  const pointerFrame = useRef<number | null>(null)

  const handlePointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>): void => {
      const node = appRef.current
      if (!node || pointerFrame.current !== null) {
        return
      }
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        return
      }
      const x = event.clientX
      const y = event.clientY
      pointerFrame.current = requestAnimationFrame(() => {
        pointerFrame.current = null
        node.style.setProperty('--mx', `${x}px`)
        node.style.setProperty('--my', `${y}px`)
      })
    },
    []
  )

  useEffect(() => {
    return () => {
      if (pointerFrame.current !== null) {
        cancelAnimationFrame(pointerFrame.current)
      }
    }
  }, [])

  useEffect(() => {
    const offStatus = window.tinytrain.onStatus((value) => setStatus(value as Json))
    const offEvent = window.tinytrain.onEvent((value) => {
      const event = value as { method: string; params: ProgressState }
      if (event.method === 'training.progress') {
        setProgress(event.params)
      }
    })
    window.tinytrain
      .getStatus()
      .then((value) => setStatus(value as Json))
      .catch(() => undefined)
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
    setPreviewing(true)
    setError(null)
    setNotice(null)
    setResult(null)
    setProgress(null)
    setProfile(null)
    setPreview(null)
    setTarget('')
    setExcluded([])

    const inspectPromise = window.tinytrain.inspectDataset({ path })
    const previewPromise = window.tinytrain.previewDataset({ path, limit: PREVIEW_ROWS })

    try {
      const response = await inspectPromise
      if (response.ok) {
        setProfile(response.profile)
        const suggested =
          response.profile.suggestedTarget ?? response.profile.columns[0]?.name ?? ''
        setTarget(suggested)
      } else {
        setDatasetPath(null)
        setError(friendlyError(response.error))
      }
    } catch (err) {
      setDatasetPath(null)
      setError(String(err))
    } finally {
      setInspecting(false)
    }

    try {
      const previewResponse = await previewPromise
      if (previewResponse.ok) {
        setPreview(previewResponse.preview)
      }
    } catch {
      // preview is best-effort; profiling still succeeded
    } finally {
      setPreviewing(false)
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

  const toggleExcluded = useCallback(
    (name: string): void => {
      if (name === target) {
        return
      }
      setExcluded((current) =>
        current.includes(name)
          ? current.filter((entry) => entry !== name)
          : [...current, name]
      )
    },
    [target]
  )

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
        ...(excluded.length > 0 ? { dropColumns: excluded } : {}),
        ...(exportEnabled && destination ? { exportDir: destination } : {})
      })
      if (response.ok) {
        setResult(response.result)
      } else if (response.error.kind === 'training.cancelled') {
        setNotice('Training cancelled.')
      } else {
        setError(friendlyError(response.error))
      }
    } catch (err) {
      setError(String(err))
    } finally {
      setRunning(false)
    }
  }, [chooseExportDir, datasetPath, excluded, exportDir, exportEnabled, model, target, task])

  const cancel = useCallback(async (): Promise<void> => {
    try {
      await window.tinytrain.cancel()
    } catch (err) {
      setError(String(err))
    }
  }, [])

  const state = status?.['state'] ? String(status['state']) : 'connecting…'
  const engineReady = state === 'running' && Boolean(handshake)
  const metrics = (result?.['metrics'] as Json | undefined) ?? undefined
  const rows = (result?.['rows'] as Json | undefined) ?? undefined
  const artifacts = (result?.['artifacts'] as Json | undefined) ?? undefined
  const resultFeatures = (result?.['features'] as Json | undefined) ?? undefined
  const resultTask = typeof result?.['task'] === 'string' ? String(result['task']) : null
  const importance: FeatureImportance[] = Array.isArray(result?.['featureImportance'])
    ? (result['featureImportance'] as FeatureImportance[]).slice(0, 6)
    : []
  const maxImportance = Math.max(
    1e-9,
    ...importance.map((entry) => Math.abs(entry.importance))
  )
  const bundleDir =
    typeof artifacts?.['bundleDir'] === 'string' ? String(artifacts['bundleDir']) : null
  const reportPath =
    typeof artifacts?.['reportPath'] === 'string' ? String(artifacts['reportPath']) : null
  const droppedRequested = Array.isArray(resultFeatures?.['droppedRequested'])
    ? (resultFeatures['droppedRequested'] as string[])
    : []

  const targetColumn = profile?.columns.find((column) => column.name === target)
  const detectedTask = targetColumn?.inferredTask ?? null
  const featureColumns = profile
    ? profile.columns.filter((column) => column.name !== target)
    : []
  const includedCount = featureColumns.filter(
    (column) => !excluded.includes(column.name)
  ).length
  const columnMeta = new Map(
    (profile?.columns ?? []).map((column) => [column.name, column] as const)
  )
  const canTrain =
    engineReady &&
    Boolean(datasetPath) &&
    Boolean(target) &&
    Boolean(model) &&
    !inspecting &&
    includedCount > 0

  return (
    <MotionConfig reducedMotion="user">
      <div className="app" ref={appRef} onPointerMove={handlePointerMove}>
        <header className="hero">
          <div className="aurora-field" aria-hidden="true">
            <motion.span
              className="aurora aurora-a"
              animate={
                reduceMotion
                  ? undefined
                  : {
                      x: [0, 36, -18, 0],
                      y: [0, -20, 14, 0],
                      scale: [1, 1.1, 0.96, 1]
                    }
              }
              transition={{ duration: 18, repeat: Infinity, ease: 'easeInOut' }}
            />
            <motion.span
              className="aurora aurora-b"
              animate={
                reduceMotion
                  ? undefined
                  : {
                      x: [0, -30, 20, 0],
                      y: [0, 18, -14, 0],
                      scale: [1, 0.94, 1.08, 1]
                    }
              }
              transition={{ duration: 22, repeat: Infinity, ease: 'easeInOut' }}
            />
          </div>

          <motion.div
            className="hero-copy"
            variants={heroContainer}
            initial="hidden"
            animate="show"
          >
            <motion.p className="eyebrow" variants={heroItem}>
              Offline · CPU-only · tabular
            </motion.p>
            <motion.div className="brand" variants={heroItem}>
              <div className="brand-mark" aria-hidden="true">
                {[0.45, 0.72, 1].map((height, index) => (
                  <motion.span
                    key={height}
                    style={{ height: `${height * 100}%` }}
                    animate={
                      reduceMotion
                        ? undefined
                        : { scaleY: [0.45, 1, 0.62, 0.86, 1] }
                    }
                    transition={{
                      duration: 2.6,
                      repeat: Infinity,
                      ease: 'easeInOut',
                      delay: index * 0.18
                    }}
                  />
                ))}
              </div>
              <h1>TinyTrain</h1>
            </motion.div>
            <motion.p className="lede" variants={heroItem}>
              Bring a CSV. Profile it, shape the feature set, train, and export — all on
              this machine.
            </motion.p>
          </motion.div>

          <motion.div
            className="engine-pill"
            data-state={state}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.35, duration: 0.5, ease: EASE }}
          >
            <motion.span
              className="dot"
              animate={
                engineReady && !reduceMotion
                  ? { scale: [1, 1.4, 1], opacity: [1, 0.7, 1] }
                  : undefined
              }
              transition={{ duration: 2.2, repeat: Infinity, ease: 'easeInOut' }}
            />
            <span className="pill-state">{state}</span>
            {handshake && (
              <span className="pill-meta">
                v{String(handshake['engineVersion'])} · {models.length} models
              </span>
            )}
          </motion.div>
        </header>

        <motion.section
          className="card"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.12, duration: 0.5, ease: EASE }}
        >
          <h2>
            <span className="step">01</span> <Database size={16} /> Dataset
          </h2>
          <div className="actions">
            <button
              type="button"
              className="secondary"
              onClick={() => void chooseCsv()}
              disabled={running || inspecting}
            >
              <FileSpreadsheet size={16} />
              Choose CSV…
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => void loadSample()}
              disabled={running || inspecting}
            >
              <Sparkles size={16} />
              Load sample (Iris)
            </button>
          </div>

          {datasetPath && <p className="muted path">{datasetPath}</p>}

          {inspecting && !profile && (
            <div className="dataset-workbench loading" aria-busy="true">
              <div className="preview-pane">
                <div className="pane-head">
                  <h3>
                    <Table2 size={14} /> Preview
                  </h3>
                  <span className="badge">loading…</span>
                </div>
                <PreviewSkeleton columns={5} />
              </div>
              <aside className="feature-pane">
                <div className="pane-head">
                  <h3>
                    <SlidersHorizontal size={14} /> Feature set
                  </h3>
                  <span className="badge">…</span>
                </div>
                <div className="feature-skeleton">
                  {Array.from({ length: 5 }).map((_, index) => (
                    <span
                      className="skeleton-cell"
                      key={index}
                      style={{
                        width: '100%',
                        animationDelay: `${index * 90}ms`
                      }}
                    />
                  ))}
                </div>
              </aside>
            </div>
          )}

          {profile && (
            <>
              <motion.div
                className="stats"
                variants={statsContainer}
                initial="hidden"
                animate="show"
              >
                <Stat label="Rows" value={profile.rows} />
                <Stat label="Columns" value={profile.columnCount} />
                <Stat label="Numeric" value={profile.numericColumns} />
                <Stat label="Categorical" value={profile.categoricalColumns} />
                <Stat label="Missing cells" value={profile.missingCells} />
              </motion.div>

              <div className="dataset-workbench">
                <div className="preview-pane">
                  <div className="pane-head">
                    <h3>
                      <Table2 size={14} /> Preview
                    </h3>
                    <span className="badge">
                      {previewing
                        ? 'loading…'
                        : preview
                          ? `${preview.rows.length}${preview.truncated ? '+' : ''} rows`
                          : 'unavailable'}
                    </span>
                  </div>
                  <AnimatePresence mode="wait" initial={false}>
                    {preview ? (
                      <motion.div
                        key="preview"
                        className="preview-scroll"
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.25 }}
                      >
                        <table className="preview-table">
                          <thead>
                            <tr>
                              {preview.columns.map((name) => {
                                const meta = columnMeta.get(name)
                                const isTarget = name === target
                                const isExcluded = excluded.includes(name)
                                return (
                                  <th
                                    key={name}
                                    className={`${isTarget ? 'is-target' : ''}${
                                      isExcluded ? ' is-excluded' : ''
                                    }`}
                                  >
                                    <span className="col-head">
                                      <span
                                        className={`type-dot ${
                                          meta?.numeric ? 'num' : 'cat'
                                        }`}
                                      />
                                      <span className="col-name">{name}</span>
                                      {isTarget && <span className="tag">target</span>}
                                    </span>
                                  </th>
                                )
                              })}
                            </tr>
                          </thead>
                          <tbody>
                            {preview.rows.map((row, rowIndex) => (
                              <motion.tr
                                key={rowIndex}
                                initial={{ opacity: 0, y: 5 }}
                                animate={{ opacity: 1, y: 0 }}
                                transition={{
                                  delay: rowIndex * 0.025,
                                  duration: 0.25
                                }}
                              >
                                {preview.columns.map((name) => {
                                  const isTarget = name === target
                                  const isExcluded = excluded.includes(name)
                                  return (
                                    <td
                                      key={name}
                                      className={`${isTarget ? 'is-target' : ''}${
                                        isExcluded ? ' is-excluded' : ''
                                      }`}
                                      title={formatCell(row[name])}
                                    >
                                      {formatCell(row[name])}
                                    </td>
                                  )
                                })}
                              </motion.tr>
                            ))}
                          </tbody>
                        </table>
                      </motion.div>
                    ) : previewing ? (
                      <motion.div
                        key="skeleton"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                      >
                        <PreviewSkeleton columns={profile.columnCount} />
                      </motion.div>
                    ) : (
                      <motion.p
                        key="empty"
                        className="muted pane-empty"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                      >
                        No preview available for this dataset.
                      </motion.p>
                    )}
                  </AnimatePresence>
                </div>

                <aside className="feature-pane">
                  <div className="pane-head">
                    <h3>
                      <SlidersHorizontal size={14} /> Feature set
                    </h3>
                    <span className="badge">
                      {includedCount} of {featureColumns.length}
                    </span>
                  </div>
                  <p className="hint">Toggle a column off to exclude it from training.</p>
                  <div className="feature-list">
                    {profile.columns.map((column, index) => {
                      const isTarget = column.name === target
                      const isExcluded = excluded.includes(column.name)
                      return (
                        <motion.button
                          type="button"
                          key={column.name}
                          style={{ animationDelay: `${index * 35}ms` }}
                          className={`feature-row${isTarget ? ' is-target' : ''}${
                            isExcluded ? ' is-excluded' : ''
                          }`}
                          onClick={() => toggleExcluded(column.name)}
                          disabled={isTarget || running}
                          aria-pressed={isTarget ? true : !isExcluded}
                          title={
                            isTarget
                              ? 'Target columns cannot be excluded'
                              : 'Toggle feature'
                          }
                          whileHover={
                            isTarget || running ? undefined : { x: 3 }
                          }
                          whileTap={
                            isTarget || running ? undefined : { scale: 0.985 }
                          }
                        >
                          <span
                            className={`type-dot ${column.numeric ? 'num' : 'cat'}`}
                          />
                          <span className="feature-name">{column.name}</span>
                          <span className="feature-meta">
                            {column.missing > 0
                              ? `${column.missing} missing`
                              : `${column.unique} unique`}
                          </span>
                          {isTarget ? (
                            <span className="tag">target</span>
                          ) : (
                            <span
                              className={`switch${isExcluded ? '' : ' on'}`}
                              aria-hidden="true"
                            >
                              <motion.span
                                animate={{ x: isExcluded ? 0 : 13 }}
                                transition={{
                                  type: 'spring',
                                  stiffness: 500,
                                  damping: 32
                                }}
                              />
                            </span>
                          )}
                        </motion.button>
                      )
                    })}
                  </div>
                  {excluded.length > 0 && (
                    <button
                      type="button"
                      className="link-button"
                      onClick={() => setExcluded([])}
                      disabled={running}
                    >
                      <RotateCcw size={13} />
                      Reset exclusions
                    </button>
                  )}
                </aside>
              </div>
              <p className="muted path cache-path">Parquet cache: {profile.parquetPath}</p>
            </>
          )}

          {!profile && !inspecting && (
            <p className="muted">
              Choose a CSV file or load the bundled Iris sample to begin.
            </p>
          )}
        </motion.section>

        <motion.section
          className="card"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2, duration: 0.5, ease: EASE }}
        >
          <h2>
            <span className="step">02</span> <Cpu size={16} /> Configuration
          </h2>
          <div className="field-grid">
            <label className="field">
              <span>Target column</span>
              <select
                value={target}
                onChange={(event) => {
                  const nextTarget = event.target.value
                  setTarget(nextTarget)
                  setExcluded((current) =>
                    current.filter((name) => name !== nextTarget)
                  )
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

          <div className="run-summary">
            <span className="summary-chip">
              <Target size={13} /> Target <strong>{target || '—'}</strong>
            </span>
            <span className="summary-chip">
              <Layers size={13} /> <strong>{includedCount}</strong> features
            </span>
            {excluded.length > 0 && (
              <span className="summary-chip warn">
                <EyeOff size={13} /> {excluded.length} excluded
              </span>
            )}
          </div>

          <label className="check">
            <input
              type="checkbox"
              checked={exportEnabled}
              onChange={(event) => setExportEnabled(event.target.checked)}
              disabled={running}
            />
            <span>
              <FolderDown size={14} /> Export model bundle + HTML report
            </span>
          </label>

          {exportEnabled && (
            <div className="export-row">
              <button
                type="button"
                className="secondary"
                onClick={() => void chooseExportDir()}
                disabled={running}
              >
                <FolderDown size={16} />
                Choose folder…
              </button>
              <span className="muted path">{exportDir ?? 'No folder selected'}</span>
            </div>
          )}

          <div className="actions">
            <button onClick={() => void run()} disabled={running || !canTrain}>
              {running ? (
                <LoaderCircle size={16} className="spin" />
              ) : (
                <Play size={16} />
              )}
              {running ? 'Training…' : 'Train model'}
            </button>
            {running && (
              <button type="button" className="danger" onClick={() => void cancel()}>
                <X size={16} />
                Cancel
              </button>
            )}
          </div>

          {progress && (
            <>
              <div
                className={`progress${running ? ' active' : ''}`}
                aria-label="training progress"
              >
                <motion.div
                  className="bar"
                  animate={{
                    width: `${Math.round(
                      Math.max(0, Math.min(1, progress.progress)) * 100
                    )}%`
                  }}
                  transition={
                    reduceMotion
                      ? { duration: 0 }
                      : { type: 'spring', stiffness: 120, damping: 20 }
                  }
                />
              </div>
              <p className="muted">
                {progress.phase} — {progress.message ?? ''}
              </p>
            </>
          )}

          <AnimatePresence>
            {notice && (
              <motion.p
                key="notice"
                className="notice"
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
              >
                <Info size={14} /> {notice}
              </motion.p>
            )}
            {error && (
              <motion.p
                key="error"
                className="error"
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
              >
                <CircleX size={14} /> {error}
              </motion.p>
            )}
          </AnimatePresence>
        </motion.section>

        <AnimatePresence>
          {result && (
            <motion.section
              className="card"
              key="result"
              initial={{ opacity: 0, y: 24, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -16, scale: 0.99 }}
              transition={{ type: 'spring', stiffness: 220, damping: 26 }}
            >
              <h2>
                <span className="step">03</span> <Trophy size={16} /> Result
              </h2>
              <p className="muted">
                {String(result['modelLabel'])} · target {String(result['target'])}
                {rows
                  ? ` · ${String(rows['train'])} train / ${String(rows['test'])} test`
                  : ''}
                {droppedRequested.length > 0
                  ? ` · ${droppedRequested.length} excluded`
                  : ''}
              </p>

              {metrics && resultTask === 'regression' ? (
                <motion.div
                  className="metrics"
                  variants={metricsContainer}
                  initial="hidden"
                  animate="show"
                >
                  <Metric label="R²" value={metrics['r2']} />
                  <Metric label="RMSE" value={metrics['rmse']} />
                  <Metric label="MAE" value={metrics['mae']} />
                  {asNumber(metrics['mape']) !== null && (
                    <Metric label="MAPE" value={metrics['mape']} percent />
                  )}
                </motion.div>
              ) : (
                metrics && (
                  <motion.div
                    className="metrics"
                    variants={metricsContainer}
                    initial="hidden"
                    animate="show"
                  >
                    <Metric label="Accuracy" value={metrics['accuracy']} />
                    <Metric label="Balanced acc." value={metrics['balancedAccuracy']} />
                    <Metric label="Macro F1" value={metrics['f1Macro']} />
                    {asNumber(metrics['rocAuc']) !== null && (
                      <Metric label="ROC AUC" value={metrics['rocAuc']} />
                    )}
                  </motion.div>
                )
              )}

              {importance.length > 0 && (
                <motion.div
                  className="importance"
                  key={String(result['timingMs'])}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 0.15 }}
                >
                  <h3>
                    <ChartColumn size={14} /> Top features
                  </h3>
                  {importance.map((entry, index) => (
                    <div className="importance-row" key={entry.feature}>
                      <span className="importance-label">{entry.feature}</span>
                      <span className="importance-bar">
                        <motion.span
                          style={{
                            width: `${Math.round(
                              (Math.abs(entry.importance) / maxImportance) * 100
                            )}%`,
                            transformOrigin: 'left center'
                          }}
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={{
                            duration: 0.7,
                            delay: index * 0.07,
                            ease: EASE
                          }}
                        />
                      </span>
                      <span className="importance-value">
                        {entry.importance.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </motion.div>
              )}

              {artifacts && (
                <motion.div
                  className="artifacts"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 0.25 }}
                >
                  <h3>
                    <FolderOpen size={14} /> Exported artifacts
                  </h3>
                  <div className="actions">
                    {reportPath && (
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => void window.tinytrain.openPath(reportPath)}
                      >
                        <FileText size={16} />
                        Open report
                      </button>
                    )}
                    {bundleDir && (
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => void window.tinytrain.openPath(bundleDir)}
                      >
                        <FolderOpen size={16} />
                        Open model folder
                      </button>
                    )}
                  </div>
                  {bundleDir && <p className="muted path">{bundleDir}</p>}
                </motion.div>
              )}
            </motion.section>
          )}
        </AnimatePresence>
      </div>
    </MotionConfig>
  )
}
