import {
  AnimatePresence,
  MotionConfig,
  motion,
  useReducedMotion,
  type Variants
} from 'framer-motion'
import {
  BadgeCheck,
  AlertTriangle,
  Boxes,
  BrainCircuit,
  ChartColumn,
  Check,
  ChevronDown,
  CircleDot,
  CircleX,
  Cpu,
  Database,
  EyeOff,
  FileSpreadsheet,
  FileText,
  FolderDown,
  FolderOpen,
  Hash,
  History,
  Info,
  Layers,
  LayoutGrid,
  LoaderCircle,
  Play,
  RotateCcw,
  Rows3,
  ShieldCheck,
  Sigma,
  SlidersHorizontal,
  Sparkle,
  Sparkles,
  Table2,
  Target,
  TrendingUp,
  Trees,
  Trophy,
  UploadCloud,
  WifiOff,
  X,
  Columns3,
  type LucideIcon
} from 'lucide-react'
import * as Select from '@radix-ui/react-select'
import * as Tooltip from '@radix-ui/react-tooltip'
import NumberFlow from '@number-flow/react'
import confetti from 'canvas-confetti'
import { Toaster, toast } from 'sonner'
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type PointerEvent as ReactPointerEvent,
  type ReactNode
} from 'react'

import type {
  ColumnOverride,
  DatasetPreview,
  DatasetProfile,
  EngineErrorInfo,
  PreviewCell,
  Task
} from '../../shared/types'
import ParticleField from './ParticleField'
import PredictPanel from './PredictPanel'
import HistoryPanel from './HistoryPanel'

type Json = Record<string, any>
type InferredTask = 'classification' | 'regression'
type AppView = 'train' | 'predict' | 'history'
type ClassWeight = 'none' | 'balanced'
type Calibration = 'none' | 'sigmoid' | 'isotonic'

interface ProgressState {
  phase: string
  progress: number
  message?: string
}

interface FeatureImportance {
  feature: string
  importance: number
  std?: number
}

interface ModelMeta {
  label: string
  desc: string
  icon: LucideIcon
  task: InferredTask
  trait: string
}

const TASKS: Array<{ value: Task; label: string }> = [
  { value: 'auto', label: 'Auto' },
  { value: 'classification', label: 'Classify' },
  { value: 'regression', label: 'Regress' }
]

const MODEL_META: Record<string, ModelMeta> = {
  logistic_regression: {
    label: 'Logistic Regression',
    desc: 'Fast, interpretable linear baseline',
    icon: Sigma,
    task: 'classification',
    trait: 'Fast'
  },
  random_forest_classifier: {
    label: 'Random Forest',
    desc: 'Robust ensemble of decision trees',
    icon: Trees,
    task: 'classification',
    trait: 'Robust'
  },
  hist_gradient_boosting_classifier: {
    label: 'Gradient Boosting',
    desc: 'High-accuracy boosted trees',
    icon: BrainCircuit,
    task: 'classification',
    trait: 'Accurate'
  },
  ridge_regression: {
    label: 'Ridge Regression',
    desc: 'Regularized linear regression',
    icon: TrendingUp,
    task: 'regression',
    trait: 'Fast'
  },
  random_forest_regressor: {
    label: 'Random Forest',
    desc: 'Robust ensemble of decision trees',
    icon: Trees,
    task: 'regression',
    trait: 'Robust'
  },
  hist_gradient_boosting_regressor: {
    label: 'Gradient Boosting',
    desc: 'High-accuracy boosted trees',
    icon: BrainCircuit,
    task: 'regression',
    trait: 'Accurate'
  }
}

const PREVIEW_ROWS = 12
const EASE: [number, number, number, number] = [0.2, 0.8, 0.2, 1]

const heroContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.08, delayChildren: 0.05 } }
}

const heroItem: Variants = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: { duration: 0.6, ease: EASE } }
}

const statsContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } }
}

const statsItem: Variants = {
  hidden: { opacity: 0, y: 12, scale: 0.98 },
  show: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { type: 'spring', stiffness: 320, damping: 26 }
  }
}

const metricsContainer: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.07, delayChildren: 0.1 } }
}

const metricsItem: Variants = {
  hidden: { opacity: 0, y: 14, scale: 0.96 },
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

function modelMeta(id: string): ModelMeta {
  return (
    MODEL_META[id] ?? {
      label: prettyModel(id),
      desc: 'Scikit-learn estimator',
      icon: Cpu,
      task: 'classification',
      trait: 'Model'
    }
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

function pct(value: unknown): string {
  const numeric = asNumber(value)
  return numeric === null ? '—' : `${(numeric * 100).toFixed(1)}%`
}

function fixed(value: unknown, digits = 3): string {
  const numeric = asNumber(value)
  return numeric === null ? '—' : numeric.toFixed(digits)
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

function Tip({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content className="tooltip" sideOffset={8}>
          {label}
          <Tooltip.Arrow className="tooltip-arrow" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  )
}

function SelectField({
  value,
  onChange,
  options,
  placeholder,
  disabled
}: {
  value: string
  onChange: (value: string) => void
  options: Array<{ value: string; label: string }>
  placeholder: string
  disabled?: boolean
}): JSX.Element {
  return (
    <Select.Root
      value={value || undefined}
      onValueChange={onChange}
      disabled={disabled || options.length === 0}
    >
      <Select.Trigger className="select-trigger">
        <Select.Value placeholder={placeholder} />
        <Select.Icon className="select-icon">
          <ChevronDown size={15} />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content className="select-content" position="popper" sideOffset={6}>
          <Select.Viewport className="select-viewport">
            {options.map((option) => (
              <Select.Item key={option.value} value={option.value} className="select-item">
                <Select.ItemText>{option.label}</Select.ItemText>
                <Select.ItemIndicator className="select-indicator">
                  <Check size={14} />
                </Select.ItemIndicator>
              </Select.Item>
            ))}
          </Select.Viewport>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  )
}

function Stat({
  label,
  value,
  icon: Icon
}: {
  label: string
  value: number
  icon: LucideIcon
}): JSX.Element {
  return (
    <motion.div className="stat" variants={statsItem}>
      <span className="stat-label">
        <Icon size={13} /> {label}
      </span>
      <strong className="stat-value">
        <NumberFlow value={value} format={{ maximumFractionDigits: 0 }} />
      </strong>
    </motion.div>
  )
}

function Metric({
  label,
  value,
  percent = false,
  decimals = 3
}: {
  label: string
  value: unknown
  percent?: boolean
  decimals?: number
}): JSX.Element {
  const numeric = asNumber(value)
  return (
    <motion.div className="metric" variants={metricsItem}>
      <span className="metric-label">{label}</span>
      <strong className="metric-value">
        {numeric === null ? (
          typeof value === 'string' ? (
            value
          ) : (
            '—'
          )
        ) : percent ? (
          <NumberFlow value={numeric} format={{ style: 'percent', maximumFractionDigits: 1 }} />
        ) : (
          <NumberFlow
            value={numeric}
            format={{
              minimumFractionDigits: decimals,
              maximumFractionDigits: decimals
            }}
          />
        )}
      </strong>
    </motion.div>
  )
}

function Gauge({ value, label }: { value: number; label: string }): JSX.Element {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0))
  const radius = 54
  const circumference = 2 * Math.PI * radius
  return (
    <div className="gauge">
      <svg viewBox="0 0 140 140" className="gauge-svg" aria-hidden="true">
        <defs>
          <linearGradient id="gauge-gradient" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#2dd4bf" />
            <stop offset="55%" stopColor="#38bdf8" />
            <stop offset="100%" stopColor="#818cf8" />
          </linearGradient>
        </defs>
        <circle className="gauge-track" cx="70" cy="70" r={radius} />
        <motion.circle
          className="gauge-fill"
          cx="70"
          cy="70"
          r={radius}
          stroke="url(#gauge-gradient)"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: circumference * (1 - clamped) }}
          transition={{ duration: 1.1, ease: EASE }}
          transform="rotate(-90 70 70)"
        />
      </svg>
      <div className="gauge-center">
        <span className="gauge-value">
          <NumberFlow value={clamped} format={{ style: 'percent', maximumFractionDigits: 1 }} />
        </span>
        <span className="gauge-label">{label}</span>
      </div>
    </div>
  )
}

function toPoints(xs: unknown[], ys: unknown[], invertY = false): Array<[number, number]> {
  const points: Array<[number, number]> = []
  const length = Math.min(xs.length, ys.length)
  for (let index = 0; index < length; index += 1) {
    const x = asNumber(xs[index])
    const y = asNumber(ys[index])
    if (x === null || y === null) {
      continue
    }
    const clampedX = Math.max(0, Math.min(1, x))
    const clampedY = Math.max(0, Math.min(1, y))
    points.push([clampedX * 100, (invertY ? 1 - clampedY : clampedY) * 100])
  }
  return points
}

function PathChart({
  points,
  diagonal
}: {
  points: Array<[number, number]>
  diagonal?: boolean
}): JSX.Element {
  const path = points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`)
    .join(' ')
  return (
    <svg viewBox="0 0 100 100" className="curve-chart" aria-hidden="true">
      {diagonal && <line x1={0} y1={100} x2={100} y2={0} className="curve-diagonal" />}
      {path && <path d={path} className="curve-line" />}
    </svg>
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

function StepRail({ stage }: { stage: 1 | 2 | 3 }): JSX.Element {
  const steps = [
    { n: 1, label: 'Dataset', icon: Database },
    { n: 2, label: 'Configure', icon: SlidersHorizontal },
    { n: 3, label: 'Result', icon: Trophy }
  ]
  return (
    <div className="stepper">
      {steps.map(({ n, label, icon: Icon }, index) => {
        const state = n < stage ? 'done' : n === stage ? 'active' : 'upcoming'
        return (
          <div className={`stepper-step is-${state}`} key={n}>
            <span className="stepper-dot">{n < stage ? <Check size={13} /> : <Icon size={13} />}</span>
            <span className="stepper-label">{label}</span>
            {index < steps.length - 1 && (
              <span className="stepper-line">
                <motion.span
                  initial={false}
                  animate={{ scaleX: n < stage ? 1 : 0 }}
                  transition={{ duration: 0.5, ease: EASE }}
                />
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}

export default function App(): JSX.Element {
  const reduceMotion = useReducedMotion()
  const [view, setView] = useState<AppView>('train')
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
  const [dragging, setDragging] = useState(false)

  const [exportEnabled, setExportEnabled] = useState(false)
  const [exportDir, setExportDir] = useState<string | null>(null)

  const [showAdvanced, setShowAdvanced] = useState(false)
  const [testSize, setTestSize] = useState(0.2)
  const [seed, setSeed] = useState(42)
  const [cvFolds, setCvFolds] = useState(0)
  const [tune, setTune] = useState(false)
  const [tuneIterations, setTuneIterations] = useState(12)
  const [tuneFolds, setTuneFolds] = useState(3)
  const [classWeight, setClassWeight] = useState<ClassWeight>('none')
  const [calibration, setCalibration] = useState<Calibration>('none')
  const [calibrationFolds, setCalibrationFolds] = useState(3)
  const [maxSeconds, setMaxSeconds] = useState(0)
  const [overrides, setOverrides] = useState<Record<string, ColumnOverride>>({})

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
        node.dataset.pointer = 'on'
        node.style.setProperty('--mx', `${x}px`)
        node.style.setProperty('--my', `${y}px`)
      })
    },
    []
  )

  const handleCardGlow = useCallback((event: ReactPointerEvent<HTMLElement>): void => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      return
    }
    const node = event.currentTarget
    const rect = node.getBoundingClientRect()
    node.style.setProperty('--gx', `${event.clientX - rect.left}px`)
    node.style.setProperty('--gy', `${event.clientY - rect.top}px`)
  }, [])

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
    setOverrides({})

    const inspectPromise = window.tinytrain.inspectDataset({ path })
    const previewPromise = window.tinytrain.previewDataset({ path, limit: PREVIEW_ROWS })

    try {
      const response = await inspectPromise
      if (response.ok) {
        setProfile(response.profile)
        const suggested =
          response.profile.suggestedTarget ?? response.profile.columns[0]?.name ?? ''
        setTarget(suggested)
        toast.success('Dataset ready', {
          description: `${response.profile.rows.toLocaleString()} rows · ${response.profile.columnCount} columns`
        })
      } else {
        setDatasetPath(null)
        const message = friendlyError(response.error)
        setError(message)
        toast.error('Could not read dataset', { description: message })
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

  useEffect(() => {
    const unsubscribe = window.tinytrain.onFileDropped((path) => {
      setDatasetPath(path)
      void inspect(path)
    })
    return unsubscribe
  }, [inspect])

  useEffect(() => {
    let depth = 0
    const onEnter = (event: DragEvent): void => {
      event.preventDefault()
      depth += 1
      setDragging(true)
    }
    const onOver = (event: DragEvent): void => event.preventDefault()
    const onLeave = (event: DragEvent): void => {
      event.preventDefault()
      depth = Math.max(0, depth - 1)
      if (depth === 0) {
        setDragging(false)
      }
    }
    const onDrop = (event: DragEvent): void => {
      event.preventDefault()
      depth = 0
      setDragging(false)
    }
    window.addEventListener('dragenter', onEnter)
    window.addEventListener('dragover', onOver)
    window.addEventListener('dragleave', onLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragenter', onEnter)
      window.removeEventListener('dragover', onOver)
      window.removeEventListener('dragleave', onLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [])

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

  const handleTargetChange = useCallback((next: string): void => {
    setTarget(next)
    setExcluded((current) => current.filter((name) => name !== next))
    setResult(null)
    setNotice(null)
    setError(null)
  }, [])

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
        testSize,
        seed,
        ...(cvFolds >= 2 ? { cvFolds } : {}),
        ...(tune ? { tune, tuneIterations, tuneFolds } : {}),
        ...(classWeight !== 'none' ? { classWeight } : {}),
        ...(calibration !== 'none' ? { calibration, calibrationFolds } : {}),
        ...(maxSeconds >= 1 ? { maxSeconds } : {}),
        ...(Object.keys(overrides).length > 0 ? { columns: overrides } : {}),
        ...(excluded.length > 0 ? { dropColumns: excluded } : {}),
        ...(exportEnabled && destination ? { exportDir: destination } : {})
      })
      if (response.ok) {
        setResult(response.result)
        const payload = response.result as Json
        const resultMetrics = (payload['metrics'] as Json | undefined) ?? {}
        const isReg = payload['task'] === 'regression'
        const primary = isReg ? resultMetrics['r2'] : resultMetrics['accuracy']
        const primaryText =
          typeof primary === 'number'
            ? isReg
              ? primary.toFixed(3)
              : `${(primary * 100).toFixed(1)}%`
            : ''
        toast.success('Training complete', {
          description: `${String(payload['modelLabel'])} · ${
            isReg ? 'R²' : 'Accuracy'
          } ${primaryText}`
        })
        if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
          confetti({
            particleCount: 90,
            spread: 72,
            startVelocity: 34,
            origin: { y: 0.68 },
            colors: ['#2dd4bf', '#38bdf8', '#818cf8', '#c084fc', '#fbbf24']
          })
        }
      } else if (response.error.kind === 'training.cancelled') {
        setNotice('Training cancelled.')
        toast('Training cancelled')
      } else {
        const message = friendlyError(response.error)
        setError(message)
        toast.error('Training failed', { description: message })
      }
    } catch (err) {
      const message = String(err)
      setError(message)
      toast.error('Training failed', { description: message })
    } finally {
      setRunning(false)
    }
  }, [
    chooseExportDir,
    datasetPath,
    excluded,
    exportDir,
    exportEnabled,
    model,
    target,
    task,
    testSize,
    seed,
    cvFolds,
    tune,
    tuneIterations,
    tuneFolds,
    classWeight,
    calibration,
    calibrationFolds,
    maxSeconds,
    overrides
  ])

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
  const importanceSource = Array.isArray(result?.['permutationImportance'])
    ? (result['permutationImportance'] as FeatureImportance[])
    : Array.isArray(result?.['featureImportance'])
      ? (result['featureImportance'] as FeatureImportance[])
      : []
  const importance: FeatureImportance[] = importanceSource.slice(0, 6)
  const hasPermutation = Array.isArray(result?.['permutationImportance'])
  const maxImportance = Math.max(1e-9, ...importance.map((entry) => Math.abs(entry.importance)))
  const crossValidation =
    result && result['crossValidation'] && typeof result['crossValidation'] === 'object'
      ? (result['crossValidation'] as Json)
      : null
  const tuning =
    result && result['tuning'] && typeof result['tuning'] === 'object'
      ? (result['tuning'] as Json)
      : null
  const appliedClassWeight =
    result && typeof result['classWeight'] === 'string' ? String(result['classWeight']) : 'none'
  const appliedCalibration =
    result && result['calibration'] && typeof result['calibration'] === 'object'
      ? (result['calibration'] as Json)
      : null
  const brier = asNumber(metrics?.['brierScore'])
  const cvMean = asNumber(crossValidation?.['mean'])
  const cvStd = asNumber(crossValidation?.['std'])
  const cvFoldsReported = asNumber(crossValidation?.['folds'])
  const tuningBest = asNumber(tuning?.['bestScore'])
  const tuningParams =
    tuning && tuning['bestParams'] && typeof tuning['bestParams'] === 'object'
      ? (tuning['bestParams'] as Json)
      : null
  const calibrationMethod =
    appliedCalibration && typeof appliedCalibration['method'] === 'string'
      ? String(appliedCalibration['method'])
      : null

  const rocCurve =
    metrics?.['rocCurve'] && typeof metrics['rocCurve'] === 'object'
      ? (metrics['rocCurve'] as { fpr?: unknown[]; tpr?: unknown[] })
      : null
  const rocPoints =
    rocCurve && Array.isArray(rocCurve.fpr) && Array.isArray(rocCurve.tpr)
      ? toPoints(rocCurve.fpr, rocCurve.tpr, true)
      : []
  const calibrationCurve =
    metrics?.['calibrationCurve'] && typeof metrics['calibrationCurve'] === 'object'
      ? (metrics['calibrationCurve'] as {
          meanPredicted?: unknown[]
          fractionPositive?: unknown[]
        })
      : null
  const calibrationPoints =
    calibrationCurve &&
    Array.isArray(calibrationCurve.meanPredicted) &&
    Array.isArray(calibrationCurve.fractionPositive)
      ? toPoints(calibrationCurve.meanPredicted, calibrationCurve.fractionPositive, true)
      : []
  const perClass =
    metrics?.['perClass'] && typeof metrics['perClass'] === 'object'
      ? (metrics['perClass'] as Record<string, Json>)
      : null
  const residualQuantiles =
    metrics?.['residualQuantiles'] && typeof metrics['residualQuantiles'] === 'object'
      ? (metrics['residualQuantiles'] as Json)
      : null
  const bundleDir =
    typeof artifacts?.['bundleDir'] === 'string' ? String(artifacts['bundleDir']) : null
  const reportPath =
    typeof artifacts?.['reportPath'] === 'string' ? String(artifacts['reportPath']) : null
  const droppedRequested = Array.isArray(resultFeatures?.['droppedRequested'])
    ? (resultFeatures['droppedRequested'] as string[])
    : []

  const targetColumn = profile?.columns.find((column) => column.name === target)
  const detectedTask = targetColumn?.inferredTask ?? null
  const effectiveTask: InferredTask =
    task === 'auto' ? (detectedTask ?? 'classification') : task
  const featureColumns = profile
    ? profile.columns.filter((column) => column.name !== target)
    : []
  const includedCount = featureColumns.filter(
    (column) => !excluded.includes(column.name)
  ).length
  const columnMeta = new Map(
    (profile?.columns ?? []).map((column) => [column.name, column] as const)
  )
  const modelChoices = models
    .filter((id) => modelMeta(id).task === effectiveTask)
    .map((id) => ({ id, meta: modelMeta(id) }))
  const targetOptions = (profile?.columns ?? []).map((column) => ({
    value: column.name,
    label: column.name
  }))
  const canTrain =
    engineReady &&
    Boolean(datasetPath) &&
    Boolean(target) &&
    Boolean(model) &&
    !inspecting &&
    includedCount > 0

  useEffect(() => {
    if (models.length === 0) {
      return
    }
    const compatible = models.filter((id) => modelMeta(id).task === effectiveTask)
    if (compatible.length === 0) {
      return
    }
    setModel((current) => (compatible.includes(current) ? current : (compatible[0] ?? current)))
  }, [effectiveTask, models])

  const stage: 1 | 2 | 3 = result ? 3 : profile ? 2 : 1
  const isRegression = resultTask === 'regression'
  const primaryValue = isRegression
    ? asNumber(metrics?.['r2'])
    : asNumber(metrics?.['accuracy'])
  const gaugeLabel = isRegression ? 'R²' : 'Accuracy'

  return (
    <MotionConfig reducedMotion="user">
      <Tooltip.Provider delayDuration={160}>
        <div className="app" ref={appRef} onPointerMove={handlePointerMove}>
          <div className="app-backdrop" aria-hidden="true">
            <div className="grid-overlay" />
            <ParticleField />
            <div className="spotlight" />
            <div className="grain" />
            <div className="cursor-halo" />
            <div className="cursor-dot" />
          </div>

          <header className="topbar">
            <div className="brand-mini">
              <div className="brand-mark" aria-hidden="true">
                {[0.45, 0.72, 1].map((height, index) => (
                  <motion.span
                    key={height}
                    style={{ height: `${height * 100}%` }}
                    animate={reduceMotion ? undefined : { scaleY: [0.5, 1, 0.68, 0.9, 1] }}
                    transition={{
                      duration: 2.6,
                      repeat: Infinity,
                      ease: 'easeInOut',
                      delay: index * 0.18
                    }}
                  />
                ))}
              </div>
              <div className="brand-text">
                <span className="brand-name">TinyTrain</span>
                <span className="brand-sub">offline ml studio</span>
              </div>
            </div>
            <nav className="view-nav" aria-label="Workspace">
              {(
                [
                  { id: 'train', label: 'Train', icon: Play },
                  { id: 'predict', label: 'Predict', icon: Sparkles },
                  { id: 'history', label: 'History', icon: History }
                ] as Array<{ id: AppView; label: string; icon: LucideIcon }>
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  className={`view-tab${view === id ? ' is-active' : ''}`}
                  onClick={() => setView(id)}
                  aria-pressed={view === id}
                >
                  {view === id && (
                    <motion.span
                      layoutId="view-pill"
                      className="view-pill"
                      transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    />
                  )}
                  <Icon size={14} />
                  <span className="view-label">{label}</span>
                </button>
              ))}
            </nav>
            <div className="topbar-right">
              <Tip
                label={`Engine ${state}${
                  handshake ? ` · v${String(handshake['engineVersion'])}` : ''
                }`}
              >
                <div className="engine-pill" data-state={state}>
                  <motion.span
                    className="dot"
                    animate={
                      engineReady && !reduceMotion
                        ? { scale: [1, 1.4, 1], opacity: [1, 0.6, 1] }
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
                </div>
              </Tip>
            </div>
          </header>

          {view === 'train' ? (
            <>
          <section className="hero">
            <div className="aurora-field" aria-hidden="true">
              <motion.span
                className="aurora aurora-a"
                animate={
                  reduceMotion
                    ? undefined
                    : { x: [0, 40, -20, 0], y: [0, -22, 16, 0], scale: [1, 1.12, 0.95, 1] }
                }
                transition={{ duration: 18, repeat: Infinity, ease: 'easeInOut' }}
              />
              <motion.span
                className="aurora aurora-b"
                animate={
                  reduceMotion
                    ? undefined
                    : { x: [0, -34, 22, 0], y: [0, 20, -16, 0], scale: [1, 0.94, 1.1, 1] }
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
                <Sparkle size={13} /> Offline · CPU-only · Tabular
              </motion.p>
              <motion.h1 variants={heroItem}>
                Train models on your data,
                <span className="hero-gradient">without the cloud.</span>
              </motion.h1>
              <motion.p className="lede" variants={heroItem}>
                Bring a CSV. Profile it, shape the feature set, train, evaluate, and export —
                every byte stays on this machine.
              </motion.p>
              <motion.div className="hero-chips" variants={heroItem}>
                <span className="hero-chip">
                  <ShieldCheck size={13} /> 100% local
                </span>
                <span className="hero-chip">
                  <WifiOff size={13} /> No network
                </span>
                <span className="hero-chip">
                  <Cpu size={13} /> CPU-only
                </span>
                <span className="hero-chip">
                  <Boxes size={13} /> 6 models
                </span>
              </motion.div>
            </motion.div>
          </section>

          <StepRail stage={stage} />

          <motion.section
            className="card"
            onPointerMove={handleCardGlow}
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1, duration: 0.5, ease: EASE }}
          >
            <div className="card-head">
              <h2>
                <span className="step">01</span> <Database size={17} /> Dataset
              </h2>
              {profile && (
                <span className="head-chip">
                  <Check size={13} /> loaded
                </span>
              )}
            </div>

            <div className={`import-panel${dragging ? ' is-dragging' : ''}`}>
              <div className="import-glow" aria-hidden="true" />
              <div className="dropzone">
                <span className="dropzone-icon">
                  <UploadCloud size={22} />
                </span>
                <div className="dropzone-text">
                  <strong>Drop a CSV anywhere</strong>
                  <span>or pick a file — it is profiled locally</span>
                </div>
                <div className="import-actions">
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => void chooseCsv()}
                    disabled={running || inspecting}
                  >
                    <FileSpreadsheet size={16} /> Choose CSV
                  </button>
                  <button
                    type="button"
                    className="btn btn-soft"
                    onClick={() => void loadSample()}
                    disabled={running || inspecting}
                  >
                    <Sparkles size={16} /> Load Iris sample
                  </button>
                </div>
              </div>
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
                        style={{ width: '100%', animationDelay: `${index * 90}ms` }}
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
                  <Stat label="Rows" value={profile.rows} icon={Rows3} />
                  <Stat label="Columns" value={profile.columnCount} icon={Columns3} />
                  <Stat label="Numeric" value={profile.numericColumns} icon={Hash} />
                  <Stat label="Categorical" value={profile.categoricalColumns} icon={LayoutGrid} />
                  <Stat label="Missing" value={profile.missingCells} icon={CircleDot} />
                </motion.div>

                {profile.warnings && profile.warnings.length > 0 && (
                  <div className="warnings">
                    <h3 className="subhead">
                      <AlertTriangle size={14} /> Dataset warnings
                    </h3>
                    <ul className="warning-list">
                      {profile.warnings.map((warning, index) => (
                        <li
                          key={`${warning.code}-${warning.column ?? index}`}
                          className={`is-${warning.severity}`}
                        >
                          {warning.column ? <strong>{warning.column}: </strong> : null}
                          {warning.message}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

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
                                  transition={{ delay: rowIndex * 0.025, duration: 0.25 }}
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
                            whileHover={isTarget || running ? undefined : { x: 3 }}
                            whileTap={isTarget || running ? undefined : { scale: 0.985 }}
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
                                  transition={{ type: 'spring', stiffness: 500, damping: 32 }}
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
              <p className="muted empty-hint">
                Choose a CSV file or load the bundled Iris sample to begin.
              </p>
            )}
          </motion.section>

          <motion.section
            className="card"
            onPointerMove={handleCardGlow}
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.18, duration: 0.5, ease: EASE }}
          >
            <div className="card-head">
              <h2>
                <span className="step">02</span> <SlidersHorizontal size={17} /> Configure
              </h2>
              {detectedTask && (
                <span className="head-chip">
                  <BadgeCheck size={13} /> {detectedTask}
                </span>
              )}
            </div>

            <div className="config-grid">
              <div className="field">
                <span className="field-label">Target column</span>
                <SelectField
                  value={target}
                  onChange={handleTargetChange}
                  options={targetOptions}
                  placeholder={profile ? 'Select target' : 'Choose a dataset first'}
                  disabled={running || !profile}
                />
              </div>
              <div className="field">
                <span className="field-label">Task</span>
                <div className="segmented" role="tablist" aria-label="Task">
                  {TASKS.map((option) => (
                    <button
                      key={option.value}
                      type="button"
                      role="tab"
                      aria-selected={task === option.value}
                      className={`segment${task === option.value ? ' is-active' : ''}`}
                      onClick={() => setTask(option.value)}
                      disabled={running}
                    >
                      {task === option.value && (
                        <motion.span
                          layoutId="task-pill"
                          className="segment-pill"
                          transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                        />
                      )}
                      <span className="segment-label">{option.label}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="model-section">
              <div className="model-section-head">
                <span className="field-label">Model</span>
                <span className="model-count">{modelChoices.length} available</span>
              </div>
              <div className="model-grid">
                {modelChoices.map(({ id, meta }) => {
                  const Icon = meta.icon
                  const selected = model === id
                  return (
                    <motion.button
                      key={id}
                      type="button"
                      className={`model-card${selected ? ' is-selected' : ''}`}
                      onClick={() => setModel(id)}
                      disabled={running}
                      whileHover={running ? undefined : { y: -3 }}
                      whileTap={running ? undefined : { scale: 0.985 }}
                    >
                      <span className="model-icon">
                        <Icon size={20} />
                      </span>
                      <span className="model-info">
                        <span className="model-name">{meta.label}</span>
                        <span className="model-desc">{meta.desc}</span>
                      </span>
                      <span className="model-trait">{meta.trait}</span>
                      {selected && (
                        <span className="model-check">
                          <Check size={13} />
                        </span>
                      )}
                    </motion.button>
                  )
                })}
              </div>
            </div>

            <div className="advanced">
              <button
                type="button"
                className="advanced-toggle"
                onClick={() => setShowAdvanced((value) => !value)}
                aria-expanded={showAdvanced}
                disabled={running}
              >
                <SlidersHorizontal size={15} />
                <span className="advanced-title">Advanced settings</span>
                <span className="advanced-summary">
                  seed {seed} · split {Math.round(testSize * 100)}%
                  {cvFolds >= 2 ? ` · CV ${cvFolds}` : ''}
                  {tune ? ` · tuned ${tuneIterations}×` : ''}
                  {classWeight === 'balanced' ? ' · balanced' : ''}
                  {calibration !== 'none' ? ` · ${calibration}` : ''}
                  {Object.keys(overrides).length > 0
                    ? ` · ${Object.keys(overrides).length} override${
                        Object.keys(overrides).length === 1 ? '' : 's'
                      }`
                    : ''}
                </span>
                <ChevronDown
                  size={15}
                  className={`advanced-chevron${showAdvanced ? ' is-open' : ''}`}
                />
              </button>
              <AnimatePresence initial={false}>
                {showAdvanced && (
                  <motion.div
                    className="advanced-body"
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.25, ease: EASE }}
                  >
                    <div className="advanced-grid">
                      <label className="field">
                        <span className="field-label">Test split</span>
                        <input
                          className="text-input"
                          type="number"
                          min={0.05}
                          max={0.5}
                          step={0.05}
                          value={testSize}
                          onChange={(event) =>
                            setTestSize(
                              Math.min(0.5, Math.max(0.05, Number(event.target.value) || 0.2))
                            )
                          }
                          disabled={running}
                        />
                        <span className="field-hint">
                          {Math.round(testSize * 100)}% held out ·{' '}
                          {Math.round((1 - testSize) * 100)}% trained
                        </span>
                      </label>
                      <label className="field">
                        <span className="field-label">Random seed</span>
                        <input
                          className="text-input"
                          type="number"
                          min={0}
                          step={1}
                          value={seed}
                          onChange={(event) =>
                            setSeed(Math.max(0, Math.floor(Number(event.target.value) || 0)))
                          }
                          disabled={running}
                        />
                        <span className="field-hint">Reproducible splits and folds</span>
                      </label>
                      <label className="field">
                        <span className="field-label">CV folds</span>
                        <input
                          className="text-input"
                          type="number"
                          min={0}
                          max={10}
                          step={1}
                          value={cvFolds}
                          onChange={(event) =>
                            setCvFolds(
                              Math.min(10, Math.max(0, Math.floor(Number(event.target.value) || 0)))
                            )
                          }
                          disabled={running}
                        />
                        <span className="field-hint">
                          {cvFolds >= 2 ? `${cvFolds}-fold report` : 'Off (0)'}
                        </span>
                      </label>
                      <label className="field">
                        <span className="field-label">Max seconds</span>
                        <input
                          className="text-input"
                          type="number"
                          min={0}
                          step={1}
                          value={maxSeconds}
                          onChange={(event) =>
                            setMaxSeconds(
                              Math.max(0, Math.floor(Number(event.target.value) || 0))
                            )
                          }
                          disabled={running}
                        />
                        <span className="field-hint">
                          {maxSeconds >= 1 ? `Hard cap ${maxSeconds}s` : 'No time limit'}
                        </span>
                      </label>
                    </div>

                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={tune}
                        onChange={(event) => setTune(event.target.checked)}
                        disabled={running}
                      />
                      <span>
                        <strong>Tune hyperparameters</strong>
                        <span className="field-hint">
                          Randomized search on the training split only
                        </span>
                      </span>
                    </label>

                    {tune && (
                      <div className="advanced-grid">
                        <label className="field">
                          <span className="field-label">Tune iterations</span>
                          <input
                            className="text-input"
                            type="number"
                            min={1}
                            max={100}
                            step={1}
                            value={tuneIterations}
                            onChange={(event) =>
                              setTuneIterations(
                                Math.min(
                                  100,
                                  Math.max(1, Math.floor(Number(event.target.value) || 1))
                                )
                              )
                            }
                            disabled={running}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">Tune folds</span>
                          <input
                            className="text-input"
                            type="number"
                            min={2}
                            max={10}
                            step={1}
                            value={tuneFolds}
                            onChange={(event) =>
                              setTuneFolds(
                                Math.min(
                                  10,
                                  Math.max(2, Math.floor(Number(event.target.value) || 2))
                                )
                              )
                            }
                            disabled={running}
                          />
                        </label>
                      </div>
                    )}

                    {effectiveTask === 'classification' && (
                      <div className="advanced-grid">
                        <label className="field">
                          <span className="field-label">Class weight</span>
                          <select
                            className="text-input"
                            value={classWeight}
                            onChange={(event) =>
                              setClassWeight(event.target.value as ClassWeight)
                            }
                            disabled={running}
                          >
                            <option value="none">None</option>
                            <option value="balanced">Balanced</option>
                          </select>
                          <span className="field-hint">Compensate for class imbalance</span>
                        </label>
                        <label className="field">
                          <span className="field-label">Calibration</span>
                          <select
                            className="text-input"
                            value={calibration}
                            onChange={(event) =>
                              setCalibration(event.target.value as Calibration)
                            }
                            disabled={running}
                          >
                            <option value="none">None</option>
                            <option value="sigmoid">Sigmoid</option>
                            <option value="isotonic">Isotonic</option>
                          </select>
                          <span className="field-hint">Recalibrate predicted probabilities</span>
                        </label>
                        {calibration !== 'none' && (
                          <label className="field">
                            <span className="field-label">Calibration folds</span>
                            <input
                              className="text-input"
                              type="number"
                              min={2}
                              max={10}
                              step={1}
                              value={calibrationFolds}
                              onChange={(event) =>
                                setCalibrationFolds(
                                  Math.min(
                                    10,
                                    Math.max(2, Math.floor(Number(event.target.value) || 2))
                                  )
                                )
                              }
                              disabled={running}
                            />
                          </label>
                        )}
                      </div>
                    )}

                    {featureColumns.length > 0 && (
                      <div className="override-section">
                        <h3 className="subhead">
                          <Columns3 size={14} /> Column overrides
                        </h3>
                        <p className="hint">
                          Rename a column or force its type. “Ignore” drops it from training.
                        </p>
                        <div className="override-list">
                          {featureColumns.map((column) => {
                            const override = overrides[column.name]
                            return (
                              <div className="override-row" key={column.name}>
                                <span className="override-name" title={column.name}>
                                  <span
                                    className={`type-dot ${column.numeric ? 'num' : 'cat'}`}
                                  />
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
                                      type: event.target.value as
                                        | 'auto'
                                        | ColumnOverride['type']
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
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            <div className="run-summary">
              <span className="summary-chip">
                <Target size={13} /> Target <strong>{target || '—'}</strong>
              </span>
              <span className="summary-chip">
                <Layers size={13} /> <strong>{includedCount}</strong> features
              </span>
              {excluded.length > 0 && (
                <Tip label={excluded.join(', ')}>
                  <span className="summary-chip warn">
                    <EyeOff size={13} /> {excluded.length} excluded
                  </span>
                </Tip>
              )}
            </div>

            <button
              type="button"
              className={`toggle-row${exportEnabled ? ' is-on' : ''}`}
              onClick={() => setExportEnabled((value) => !value)}
              disabled={running}
              aria-pressed={exportEnabled}
            >
              <span className={`switch${exportEnabled ? ' on' : ''}`} aria-hidden="true">
                <motion.span
                  animate={{ x: exportEnabled ? 13 : 0 }}
                  transition={{ type: 'spring', stiffness: 500, damping: 32 }}
                />
              </span>
              <span className="toggle-text">
                <FolderDown size={15} /> Export model bundle + HTML report
              </span>
            </button>

            {exportEnabled && (
              <div className="export-row">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void chooseExportDir()}
                  disabled={running}
                >
                  <FolderDown size={16} /> Choose folder
                </button>
                <span className="muted path">{exportDir ?? 'No folder selected'}</span>
              </div>
            )}

            <div className="actions">
              <button
                className="btn btn-primary"
                onClick={() => void run()}
                disabled={running || !canTrain}
              >
                {running ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
                {running ? 'Training…' : 'Train model'}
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
                    <NumberFlow
                      value={Math.round(
                        Math.max(0, Math.min(1, progress.progress)) * 100
                      )}
                      format={{ maximumFractionDigits: 0 }}
                    />
                    %
                  </span>
                </div>
                <div className={`progress${running ? ' active' : ''}`} aria-label="training progress">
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
                <p className="progress-msg">{progress.message}</p>
              </div>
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
                className="card result-card"
                key="result"
                onPointerMove={handleCardGlow}
                data-task={resultTask ?? ''}
                data-model={String(result['model'] ?? '')}
                data-metrics={metrics ? JSON.stringify(metrics) : ''}
                initial={{ opacity: 0, y: 26, scale: 0.985 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -16, scale: 0.99 }}
                transition={{ type: 'spring', stiffness: 220, damping: 26 }}
              >
                <div className="card-head">
                  <h2>
                    <span className="step">03</span> <Trophy size={17} /> Result
                  </h2>
                  {resultTask && (
                    <span className="head-chip accent">
                      <BadgeCheck size={13} /> {resultTask}
                    </span>
                  )}
                </div>
                <p className="result-meta">
                  {String(result['modelLabel'])} · target {String(result['target'])}
                  {rows ? ` · ${String(rows['train'])} train / ${String(rows['test'])} test` : ''}
                  {droppedRequested.length > 0
                    ? ` · ${droppedRequested.length} excluded`
                    : ''}
                </p>

                <div className="result-grid">
                  <div className="gauge-wrap">
                    <Gauge value={primaryValue ?? 0} label={gaugeLabel} />
                    <span className="gauge-caption">holdout {gaugeLabel.toLowerCase()}</span>
                  </div>

                  {metrics && isRegression ? (
                    <motion.div
                      className="metrics"
                      variants={metricsContainer}
                      initial="hidden"
                      animate="show"
                    >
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
                        <Metric label="Balanced acc." value={metrics['balancedAccuracy']} percent />
                        <Metric label="Macro F1" value={metrics['f1Macro']} percent />
                        {asNumber(metrics['rocAuc']) !== null && (
                          <Metric label="ROC AUC" value={metrics['rocAuc']} percent />
                        )}
                      </motion.div>
                    )
                  )}
                </div>

                {isRegression && residualQuantiles && (
                  <motion.div
                    className="residuals"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.1 }}
                  >
                    <h3 className="subhead">
                      <TrendingUp size={14} /> Residual distribution
                    </h3>
                    <div className="diag-grid">
                      {(
                        [
                          ['min', 'Min'],
                          ['p10', 'P10'],
                          ['p25', 'P25'],
                          ['median', 'Median'],
                          ['p75', 'P75'],
                          ['p90', 'P90'],
                          ['max', 'Max'],
                          ['std', 'Std']
                        ] as Array<[string, string]>
                      ).map(([key, label]) => (
                        <div className="diag-item" key={key}>
                          <span className="diag-label">{label}</span>
                          <strong className="diag-value">
                            {fixed(residualQuantiles[key])}
                          </strong>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}

                {!isRegression && (rocPoints.length > 0 || calibrationPoints.length > 0) && (
                  <motion.div
                    className="curves"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.1 }}
                  >
                    <div className="curve-grid">
                      {rocPoints.length > 0 && (
                        <div className="curve-panel">
                          <h3 className="subhead">
                            <ChartColumn size={14} /> ROC curve
                          </h3>
                          <PathChart points={rocPoints} diagonal />
                          <span className="curve-caption">
                            AUC {fixed(metrics?.['rocAuc'])}
                          </span>
                        </div>
                      )}
                      {calibrationPoints.length > 0 && (
                        <div className="curve-panel">
                          <h3 className="subhead">
                            <Target size={14} /> Calibration
                          </h3>
                          <PathChart points={calibrationPoints} diagonal />
                          <span className="curve-caption">observed vs predicted</span>
                        </div>
                      )}
                    </div>
                  </motion.div>
                )}

                {!isRegression && perClass && Object.keys(perClass).length > 0 && (
                  <motion.div
                    className="per-class"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.1 }}
                  >
                    <h3 className="subhead">
                      <Layers size={14} /> Per-class performance
                    </h3>
                    <div className="preview-scroll class-scroll">
                      <table className="preview-table class-table">
                        <thead>
                          <tr>
                            <th>Class</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1</th>
                            <th>Support</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(perClass).map(([label, values]) => {
                            const row = values as Json
                            return (
                              <tr key={label}>
                                <td className="history-model">{label}</td>
                                <td>{pct(row['precision'])}</td>
                                <td>{pct(row['recall'])}</td>
                                <td>{pct(row['f1'])}</td>
                                <td>{String(row['support'] ?? '—')}</td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  </motion.div>
                )}

                {(crossValidation ||
                  tuning ||
                  appliedClassWeight !== 'none' ||
                  calibrationMethod ||
                  brier !== null) && (
                  <motion.div
                    className="diagnostics"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.12 }}
                  >
                    <h3 className="subhead">
                      <ShieldCheck size={14} /> Validation
                    </h3>
                    <div className="diag-grid">
                      {crossValidation && cvMean !== null && (
                        <div className="diag-item">
                          <span className="diag-label">
                            CV{cvFoldsReported ? ` ${cvFoldsReported}-fold` : ''}
                          </span>
                          <strong className="diag-value">
                            {cvMean.toFixed(3)}
                            {cvStd !== null ? ` ± ${cvStd.toFixed(3)}` : ''}
                          </strong>
                        </div>
                      )}
                      {tuning && tuningBest !== null && (
                        <div className="diag-item">
                          <span className="diag-label">Tuning score</span>
                          <strong className="diag-value">{tuningBest.toFixed(3)}</strong>
                        </div>
                      )}
                      {brier !== null && (
                        <div className="diag-item">
                          <span className="diag-label">Brier score</span>
                          <strong className="diag-value">{brier.toFixed(3)}</strong>
                        </div>
                      )}
                      {appliedClassWeight !== 'none' && (
                        <div className="diag-item">
                          <span className="diag-label">Class weight</span>
                          <strong className="diag-value">{appliedClassWeight}</strong>
                        </div>
                      )}
                      {calibrationMethod && (
                        <div className="diag-item">
                          <span className="diag-label">Calibration</span>
                          <strong className="diag-value">{calibrationMethod}</strong>
                        </div>
                      )}
                    </div>
                    {tuningParams && Object.keys(tuningParams).length > 0 && (
                      <pre className="diag-params">{JSON.stringify(tuningParams, null, 2)}</pre>
                    )}
                  </motion.div>
                )}

                {importance.length > 0 && (
                  <motion.div
                    className="importance"
                    key={String(result['timingMs'])}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.15 }}
                  >
                    <h3 className="subhead">
                      <ChartColumn size={14} />{' '}
                      {hasPermutation ? 'Permutation importance' : 'Top features'}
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
                            transition={{ duration: 0.7, delay: index * 0.07, ease: EASE }}
                          />
                        </span>
                        <span className="importance-value">
                          <NumberFlow
                            value={entry.importance}
                            format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
                          />
                          {typeof entry.std === 'number' ? ` ± ${entry.std.toFixed(2)}` : ''}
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
                    <h3 className="subhead">
                      <FolderOpen size={14} /> Exported artifacts
                    </h3>
                    <div className="actions">
                      {reportPath && (
                        <button
                          type="button"
                          className="btn btn-ghost"
                          onClick={() => void window.tinytrain.openPath(reportPath)}
                        >
                          <FileText size={16} /> Open report
                        </button>
                      )}
                      {bundleDir && (
                        <button
                          type="button"
                          className="btn btn-ghost"
                          onClick={() => void window.tinytrain.openPath(bundleDir)}
                        >
                          <FolderOpen size={16} /> Open model folder
                        </button>
                      )}
                    </div>
                    {bundleDir && <p className="muted path">{bundleDir}</p>}
                  </motion.div>
                )}
              </motion.section>
            )}
          </AnimatePresence>
            </>
          ) : view === 'predict' ? (
            <PredictPanel />
          ) : (
            <HistoryPanel />
          )}

          <footer className="footer">
            <span>
              <ShieldCheck size={13} /> Local-only · no telemetry · works offline
            </span>
            <span className="footer-meta">
              v{handshake ? String(handshake['engineVersion']) : '0.0.1'}
            </span>
          </footer>

          <AnimatePresence>
            {dragging && (
              <motion.div
                className="drag-overlay"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
              >
                <motion.div
                  className="drag-card"
                  initial={{ scale: 0.94 }}
                  animate={{ scale: 1 }}
                  transition={{ type: 'spring', stiffness: 300, damping: 24 }}
                >
                  <UploadCloud size={40} />
                  <strong>Drop CSV to load</strong>
                  <span>It stays on this machine.</span>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        <Toaster theme="dark" position="bottom-right" closeButton />
      </Tooltip.Provider>
    </MotionConfig>
  )
}
