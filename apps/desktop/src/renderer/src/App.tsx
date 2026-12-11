import {
  AnimatePresence,
  MotionConfig,
  motion,
  useReducedMotion,
  type Variants
} from 'framer-motion'
import {
  ArrowRight,
  BadgeCheck,
  AlertTriangle,
  Boxes,
  BrainCircuit,
  ChartColumn,
  Check,
  ChevronDown,
  CircleDot,
  CircleX,
  Copy,
  Cpu,
  Database,
  Download,
  EyeOff,
  FileSpreadsheet,
  FileText,
  FolderDown,
  FolderOpen,
  Hash,
  HelpCircle,
  History,
  Info,
  Keyboard,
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
  useMemo,
  useRef,
  useState,
  type JSX,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode
} from 'react'

import type {
  ColumnOverride,
  DatasetProfile,
  DatasetPreview,
  Task,
  ValueCount
} from '../../shared/types'
import ParticleField from './ParticleField'
import PredictPanel from './PredictPanel'
import HistoryPanel from './HistoryPanel'
import CopyButton from './components/CopyButton'
import {
  asNumber,
  fixed,
  formatCell,
  formatDuration,
  friendlyError,
  pct,
  prettyModel
} from './lib/format'
import { readStorage, writeStorage } from './lib/storage'
import { buildMetricsExport, buildRunSummary } from './lib/summary'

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

interface PersistedSettings {
  exportEnabled: boolean
  showAdvanced: boolean
  testSize: number
  seed: number
  cvFolds: number
  tune: boolean
  tuneIterations: number
  tuneFolds: number
  classWeight: ClassWeight
  calibration: Calibration
  calibrationFolds: number
  maxSeconds: number
  overrides: Record<string, ColumnOverride>
}

interface PersistedDataset {
  datasetPath: string | null
  target: string
  excluded: string[]
  task: Task
  model: string
}

const DEFAULT_SETTINGS: PersistedSettings = {
  exportEnabled: false,
  showAdvanced: false,
  testSize: 0.2,
  seed: 42,
  cvFolds: 0,
  tune: false,
  tuneIterations: 12,
  tuneFolds: 3,
  classWeight: 'none',
  calibration: 'none',
  calibrationFolds: 3,
  maxSeconds: 0,
  overrides: {}
}

const DEFAULT_DATASET: PersistedDataset = {
  datasetPath: null,
  target: '',
  excluded: [],
  task: 'auto',
  model: ''
}

const SETTINGS_KEY = 'leanml.settings'
const DATASET_KEY = 'leanml.dataset'
const VIEW_KEY = 'leanml.view'

function isView(value: unknown): value is AppView {
  return value === 'train' || value === 'predict' || value === 'history'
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
  scratch_hist_gradient_boosting_classifier: {
    label: 'Histogram GB (scratch)',
    desc: 'From-scratch histogram gradient boosting',
    icon: BrainCircuit,
    task: 'classification',
    trait: 'Custom'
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
  },
  scratch_hist_gradient_boosting_regressor: {
    label: 'Histogram GB (scratch)',
    desc: 'From-scratch histogram gradient boosting',
    icon: BrainCircuit,
    task: 'regression',
    trait: 'Custom'
  }
}

const PREVIEW_ROWS = 12
const EASE: [number, number, number, number] = [0.2, 0.8, 0.2, 1]
const VIEW_ORDER: AppView[] = ['train', 'predict', 'history']

const VIEW_TABS: Array<{ id: AppView; label: string; hint: string; icon: LucideIcon }> = [
  { id: 'train', label: 'Train', hint: 'Profile a CSV and fit a model', icon: Play },
  { id: 'predict', label: 'Predict', hint: 'Score new rows with a bundle', icon: Sparkles },
  { id: 'history', label: 'History', hint: 'Review and compare past runs', icon: History }
]

const TRAIN_PHASES: Array<{ key: string; label: string; at: number }> = [
  { key: 'validating', label: 'Validate', at: 0.05 },
  { key: 'preprocessing', label: 'Prep', at: 0.25 },
  { key: 'tuning', label: 'Tune', at: 0.35 },
  { key: 'fitting', label: 'Fit', at: 0.6 },
  { key: 'cross_validation', label: 'CV', at: 0.85 },
  { key: 'evaluating', label: 'Score', at: 0.9 },
  { key: 'writing', label: 'Write', at: 0.95 },
  { key: 'done', label: 'Done', at: 1 }
]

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

function paramText(value: unknown): string {
  if (Array.isArray(value)) {
    return value.map((entry) => String(entry)).join(', ')
  }
  return typeof value === 'string' ? value : formatCell(value)
}

function paramLabel(key: string): string {
  return key.includes('__') ? key.slice(key.lastIndexOf('__') + 2) : key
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
  diagonal,
  xLabel,
  yLabel,
  summary
}: {
  points: Array<[number, number]>
  diagonal?: boolean
  xLabel?: string
  yLabel?: string
  summary?: string
}): JSX.Element {
  const path = points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`)
    .join(' ')
  return (
    <div className="curve-figure">
      <svg
        viewBox="0 0 100 100"
        className="curve-chart"
        role="img"
        aria-label={summary ?? `${yLabel ?? 'y'} vs ${xLabel ?? 'x'}`}
      >
        {diagonal && <line x1={0} y1={100} x2={100} y2={0} className="curve-diagonal" />}
        {path && <path d={path} className="curve-line" />}
      </svg>
      {yLabel && <span className="axis-label axis-y">{yLabel}</span>}
      {xLabel && <span className="axis-label axis-x">{xLabel}</span>}
    </div>
  )
}

function MiniBars({ values, label }: { values: number[]; label: string }): JSX.Element | null {
  const max = Math.max(1, ...values.map((value) => (Number.isFinite(value) ? value : 0)))
  if (values.length === 0) {
    return null
  }
  return (
    <span className="mini-bars" role="img" aria-label={label} title={label}>
      {values.map((value, index) => (
        <span key={index} style={{ height: `${Math.max(8, (value / max) * 100)}%` }} />
      ))}
    </span>
  )
}

function ClassBalanceStrip({ entries }: { entries: ValueCount[] }): JSX.Element | null {
  const total = entries.reduce((sum, entry) => sum + entry.count, 0)
  if (total <= 0) {
    return null
  }
  const palette = ['#2dd4bf', '#38bdf8', '#818cf8', '#f472b6', '#facc15', '#fb7185']
  return (
    <div className="class-balance">
      <div className="class-balance-head">
        <span>Class balance</span>
        <span className="muted">{entries.length} classes</span>
      </div>
      <div
        className="class-balance-bar"
        role="img"
        aria-label={entries
          .map((entry) => `${entry.value}: ${entry.count}`)
          .join(', ')}
      >
        {entries.map((entry, index) => (
          <span
            key={entry.value}
            style={{
              width: `${(entry.count / total) * 100}%`,
              background: palette[index % palette.length]
            }}
            title={`${entry.value}: ${entry.count} (${pct(entry.count / total)})`}
          />
        ))}
      </div>
      <div className="class-balance-legend">
        {entries.slice(0, 6).map((entry, index) => (
          <span key={entry.value} className="class-balance-key">
            <i style={{ background: palette[index % palette.length] }} />
            {entry.value}
          </span>
        ))}
      </div>
    </div>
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
  const savedSettings = useMemo<PersistedSettings>(() => {
    const raw = readStorage<Partial<PersistedSettings> | null>(SETTINGS_KEY, DEFAULT_SETTINGS) ?? DEFAULT_SETTINGS
    return {
      ...DEFAULT_SETTINGS,
      ...raw,
      exportEnabled: Boolean(raw.exportEnabled),
      showAdvanced: Boolean(raw.showAdvanced),
      testSize: typeof raw.testSize === 'number' ? raw.testSize : DEFAULT_SETTINGS.testSize,
      seed: typeof raw.seed === 'number' ? raw.seed : DEFAULT_SETTINGS.seed,
      cvFolds: typeof raw.cvFolds === 'number' ? raw.cvFolds : DEFAULT_SETTINGS.cvFolds,
      tune: Boolean(raw.tune),
      tuneIterations:
        typeof raw.tuneIterations === 'number'
          ? raw.tuneIterations
          : DEFAULT_SETTINGS.tuneIterations,
      tuneFolds: typeof raw.tuneFolds === 'number' ? raw.tuneFolds : DEFAULT_SETTINGS.tuneFolds,
      classWeight: raw.classWeight === 'balanced' ? 'balanced' : 'none',
      calibration:
        raw.calibration === 'sigmoid' || raw.calibration === 'isotonic'
          ? raw.calibration
          : 'none',
      calibrationFolds:
        typeof raw.calibrationFolds === 'number'
          ? raw.calibrationFolds
          : DEFAULT_SETTINGS.calibrationFolds,
      maxSeconds:
        typeof raw.maxSeconds === 'number' ? raw.maxSeconds : DEFAULT_SETTINGS.maxSeconds,
      overrides:
        raw.overrides && typeof raw.overrides === 'object'
          ? (raw.overrides as Record<string, ColumnOverride>)
          : {}
    }
  }, [])
  const savedDataset = useMemo<PersistedDataset>(() => {
    const raw = readStorage<Partial<PersistedDataset> | null>(DATASET_KEY, DEFAULT_DATASET) ?? DEFAULT_DATASET
    return {
      ...DEFAULT_DATASET,
      ...raw,
      datasetPath: typeof raw.datasetPath === 'string' ? raw.datasetPath : null,
      target: typeof raw.target === 'string' ? raw.target : '',
      excluded: Array.isArray(raw.excluded)
        ? raw.excluded.filter((name): name is string => typeof name === 'string')
        : [],
      model: typeof raw.model === 'string' ? raw.model : '',
      task: raw.task === 'classification' || raw.task === 'regression' ? raw.task : 'auto'
    }
  }, [])
  const savedView = useMemo(() => readStorage<unknown>(VIEW_KEY, 'train'), [])
  const [view, setView] = useState<AppView>(isView(savedView) ? savedView : 'train')
  const [status, setStatus] = useState<Json | null>(null)
  const [handshake, setHandshake] = useState<Json | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState(savedDataset.model)
  const [task, setTask] = useState<Task>(savedDataset.task)

  const [datasetPath, setDatasetPath] = useState<string | null>(savedDataset.datasetPath)
  const [profile, setProfile] = useState<DatasetProfile | null>(null)
  const [preview, setPreview] = useState<DatasetPreview | null>(null)
  const [target, setTarget] = useState(savedDataset.target)
  const [excluded, setExcluded] = useState<string[]>(savedDataset.excluded)
  const [inspecting, setInspecting] = useState(false)
  const [previewing, setPreviewing] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [featureFilter, setFeatureFilter] = useState('')
  const [highlightColumn, setHighlightColumn] = useState<string | null>(null)

  const [exportEnabled, setExportEnabled] = useState(savedSettings.exportEnabled)
  const [exportDir, setExportDir] = useState<string | null>(null)

  const [showAdvanced, setShowAdvanced] = useState(savedSettings.showAdvanced)
  const [testSize, setTestSize] = useState(savedSettings.testSize)
  const [seed, setSeed] = useState(savedSettings.seed)
  const [cvFolds, setCvFolds] = useState(savedSettings.cvFolds)
  const [tune, setTune] = useState(savedSettings.tune)
  const [tuneIterations, setTuneIterations] = useState(savedSettings.tuneIterations)
  const [tuneFolds, setTuneFolds] = useState(savedSettings.tuneFolds)
  const [classWeight, setClassWeight] = useState<ClassWeight>(savedSettings.classWeight)
  const [calibration, setCalibration] = useState<Calibration>(savedSettings.calibration)
  const [calibrationFolds, setCalibrationFolds] = useState(savedSettings.calibrationFolds)
  const [maxSeconds, setMaxSeconds] = useState(savedSettings.maxSeconds)
  const [overrides, setOverrides] = useState<Record<string, ColumnOverride>>(
    savedSettings.overrides
  )

  const [progress, setProgress] = useState<ProgressState | null>(null)
  const [result, setResult] = useState<Json | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [showHelp, setShowHelp] = useState(false)
  const [importanceOrder, setImportanceOrder] = useState<'abs' | 'signed'>('abs')
  const [predictBundle, setPredictBundle] = useState<{ path: string; token: number } | null>(
    null
  )

  const appRef = useRef<HTMLDivElement>(null)
  const pointerFrame = useRef<number | null>(null)
  const navRefs = useRef<Array<HTMLButtonElement | null>>([])
  const startedAt = useRef<number | null>(null)
  const restoredRef = useRef(false)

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

  const refreshHandshake = useCallback(async (): Promise<void> => {
    const value = await window.leanml.handshake()
    const payload = value as Json
    setHandshake(payload)
    const available = parseModels(payload)
    setModels(available)
    setModel((current) => {
      if (current && available.includes(current)) {
        return current
      }
      return available.includes('logistic_regression')
        ? 'logistic_regression'
        : (available[0] ?? '')
    })
  }, [])

  useEffect(() => {
    const offStatus = window.leanml.onStatus((value) => setStatus(value as Json))
    const offEvent = window.leanml.onEvent((value) => {
      const event = value as { method: string; params: ProgressState }
      if (event.method === 'training.progress') {
        setProgress(event.params)
      }
    })
    window.leanml
      .getStatus()
      .then((value) => setStatus(value as Json))
      .catch(() => undefined)
    refreshHandshake().catch((err: unknown) => setError(String(err)))
    return () => {
      offStatus()
      offEvent()
    }
  }, [refreshHandshake])

  useEffect(() => {
    writeStorage(VIEW_KEY, view)
    const heading = document.getElementById(`view-heading-${view}`)
    heading?.focus({ preventScroll: true })
  }, [view])

  useEffect(() => {
    writeStorage(SETTINGS_KEY, {
      exportEnabled,
      showAdvanced,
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
    })
  }, [
    exportEnabled,
    showAdvanced,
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

  useEffect(() => {
    writeStorage(DATASET_KEY, {
      datasetPath,
      target,
      excluded,
      task,
      model
    })
  }, [datasetPath, target, excluded, task, model])

  useEffect(() => {
    if (!running) {
      startedAt.current = null
      return
    }
    startedAt.current = Date.now()
    setElapsed(0)
    const timer = window.setInterval(() => {
      setElapsed(Date.now() - (startedAt.current ?? Date.now()))
    }, 250)
    return () => window.clearInterval(timer)
  }, [running])

  const restartEngine = useCallback(async (): Promise<void> => {
    setError(null)
    setStatus({ state: 'restarting…' } as Json)
    try {
      const response = await window.leanml.restartEngine()
      if (!response.ok) {
        throw new Error(friendlyError(response.error))
      }
      await refreshHandshake()
      toast.success('Engine restarted')
    } catch (err) {
      setError(String(err))
      toast.error('Could not restart engine', { description: String(err) })
    }
  }, [refreshHandshake])

  const handleNavKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLButtonElement>, index: number): void => {
      let next: number
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
        next = (index + 1) % VIEW_ORDER.length
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
        next = (index - 1 + VIEW_ORDER.length) % VIEW_ORDER.length
      } else if (event.key === 'Home') {
        next = 0
      } else if (event.key === 'End') {
        next = VIEW_ORDER.length - 1
      } else {
        return
      }
      event.preventDefault()
      setView(VIEW_ORDER[next]!)
      navRefs.current[next]?.focus()
    },
    []
  )

  const inspect = useCallback(
    async (
      path: string,
      restore?: { target?: string; excluded?: string[]; task?: Task; model?: string }
    ): Promise<void> => {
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
      if (restore?.task) {
        setTask(restore.task)
      }
      if (restore?.model) {
        setModel(restore.model)
      }

      const inspectPromise = window.leanml.inspectDataset({ path })
      const previewPromise = window.leanml.previewDataset({ path, limit: PREVIEW_ROWS })

      try {
        const response = await inspectPromise
        if (response.ok) {
          setProfile(response.profile)
          const names = new Set(response.profile.columns.map((column) => column.name))
          const suggested =
            response.profile.suggestedTarget ?? response.profile.columns[0]?.name ?? ''
          const nextTarget =
            restore?.target && names.has(restore.target) ? restore.target : suggested
          setTarget(nextTarget)
          setExcluded(
            (restore?.excluded ?? []).filter(
              (name) => name !== nextTarget && names.has(name)
            )
          )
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
    },
    []
  )

  useEffect(() => {
    if (restoredRef.current) {
      return
    }
    restoredRef.current = true
    if (!savedDataset.datasetPath) {
      return
    }
    void inspect(savedDataset.datasetPath, {
      target: savedDataset.target || undefined,
      excluded: savedDataset.excluded,
      task: savedDataset.task,
      model: savedDataset.model || undefined
    })
  }, [inspect, savedDataset])

  const chooseCsv = useCallback(async (): Promise<void> => {
    try {
      const choice = await window.leanml.chooseCsv()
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
      const path = await window.leanml.sampleDatasetPath()
      setDatasetPath(path)
      await inspect(path)
    } catch (err) {
      setError(String(err))
    }
  }, [inspect])

  useEffect(() => {
    const unsubscribe = window.leanml.onFileDropped((path) => {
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

  const focusColumn = useCallback(
    (name: string): void => {
      setHighlightColumn(name)
      window.requestAnimationFrame(() => {
        const target = Array.from(
          document.querySelectorAll<HTMLElement>('[data-column]')
        ).find((element) => element.dataset.column === name)
        target?.scrollIntoView({
          block: 'center',
          behavior: reduceMotion ? 'auto' : 'smooth'
        })
      })
    },
    [reduceMotion]
  )

  useEffect(() => {
    if (!highlightColumn) {
      return
    }
    const timer = window.setTimeout(() => setHighlightColumn(null), 2600)
    return () => window.clearTimeout(timer)
  }, [highlightColumn])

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
      const choice = await window.leanml.chooseDirectory()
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

  const resetAdvanced = useCallback((): void => {
    setTestSize(DEFAULT_SETTINGS.testSize)
    setSeed(DEFAULT_SETTINGS.seed)
    setCvFolds(DEFAULT_SETTINGS.cvFolds)
    setTune(DEFAULT_SETTINGS.tune)
    setTuneIterations(DEFAULT_SETTINGS.tuneIterations)
    setTuneFolds(DEFAULT_SETTINGS.tuneFolds)
    setClassWeight(DEFAULT_SETTINGS.classWeight)
    setCalibration(DEFAULT_SETTINGS.calibration)
    setCalibrationFolds(DEFAULT_SETTINGS.calibrationFolds)
    setMaxSeconds(DEFAULT_SETTINGS.maxSeconds)
    setOverrides({})
  }, [])

  const openPredict = useCallback((path: string): void => {
    setPredictBundle({ path, token: Date.now() })
    setView('predict')
  }, [])

  const trainLike = useCallback(
    async (run: Json): Promise<void> => {
      setView('train')
      const path = typeof run['datasetPath'] === 'string' ? run['datasetPath'] : null
      const runTask: Task =
        run['task'] === 'classification' || run['task'] === 'regression'
          ? run['task']
          : 'auto'
      if (path) {
        setDatasetPath(path)
        await inspect(path, {
          target: typeof run['target'] === 'string' ? run['target'] : undefined,
          task: runTask,
          model: typeof run['model'] === 'string' ? run['model'] : undefined
        })
      }
      if (typeof run['seed'] === 'number') {
        setSeed(run['seed'])
      }
      if (typeof run['testSize'] === 'number') {
        setTestSize(run['testSize'])
      }
      const options = run['options']
      if (options && typeof options === 'object') {
        const values = options as Json
        if (values['classWeight'] === 'balanced' || values['classWeight'] === 'none') {
          setClassWeight(values['classWeight'])
        }
        if (values['calibration'] && typeof values['calibration'] === 'object') {
          const method = (values['calibration'] as Json)['method']
          if (method === 'sigmoid' || method === 'isotonic') {
            setCalibration(method)
          }
        }
        if (values['columnOverrides'] && typeof values['columnOverrides'] === 'object') {
          setOverrides(values['columnOverrides'] as Record<string, ColumnOverride>)
        }
      }
      toast.success('Run settings loaded')
    },
    [inspect]
  )

  const state = status?.['state'] ? String(status['state']) : 'connecting…'
  const engineReady = state === 'running' && Boolean(handshake)
  const capabilityFlags = useMemo(() => {
    const raw = (handshake?.['capabilities'] as Json | undefined) ?? {}
    return {
      crossValidation: raw['crossValidation'] !== false,
      tuning: raw['tuning'] !== false,
      calibration: raw['calibration'] !== false,
      classWeights: raw['classWeights'] !== false,
      columnOverrides: raw['columnOverrides'] !== false
    }
  }, [handshake])

  const targetColumn = profile?.columns.find((column) => column.name === target)
  const detectedTask = targetColumn?.inferredTask ?? null
  const effectiveTask: InferredTask =
    task === 'auto' ? (detectedTask ?? 'classification') : task
  const featureColumns = profile
    ? profile.columns.filter((column) => column.name !== target)
    : []
  const visibleFeatureColumns = useMemo(() => {
    const query = featureFilter.trim().toLowerCase()
    const columns = profile?.columns ?? []
    return query ? columns.filter((column) => column.name.toLowerCase().includes(query)) : columns
  }, [profile, featureFilter])
  const includedCount = featureColumns.filter(
    (column) => !excluded.includes(column.name)
  ).length
  const columnMeta = new Map(
    (profile?.columns ?? []).map((column) => [column.name, column] as const)
  )
  const modelChoices = models
    .filter((id) => modelMeta(id).task === effectiveTask)
    .map((id) => ({ id, meta: modelMeta(id) }))
  const activeModel = modelChoices.some(({ id }) => id === model)
    ? model
    : (modelChoices[0]?.id ?? '')
  const recommendedModel = useMemo(() => {
    const small = (profile?.rows ?? 0) < 500
    if (effectiveTask === 'regression') {
      return small ? 'ridge_regression' : 'hist_gradient_boosting_regressor'
    }
    return small ? 'logistic_regression' : 'hist_gradient_boosting_classifier'
  }, [effectiveTask, profile?.rows])
  const targetOptions = (profile?.columns ?? []).map((column) => ({
    value: column.name,
    label: column.name
  }))
  const testSizeValid =
    Number.isFinite(testSize) && testSize >= 0.05 && testSize <= 0.5
  const cvFoldsValid =
    Number.isInteger(cvFolds) && cvFolds >= 0 && cvFolds <= 10 && cvFolds !== 1
  const tuneValid =
    !tune ||
    (Number.isInteger(tuneIterations) &&
      tuneIterations >= 1 &&
      tuneIterations <= 100 &&
      Number.isInteger(tuneFolds) &&
      tuneFolds >= 2 &&
      tuneFolds <= 10)
  const calibrationValid =
    calibration === 'none' ||
    (Number.isInteger(calibrationFolds) && calibrationFolds >= 2 && calibrationFolds <= 10)
  const validationError = !testSizeValid
    ? 'Test split must be between 5% and 50%.'
    : !cvFoldsValid
      ? 'CV folds must be 0 (off) or between 2 and 10.'
      : !tuneValid
        ? 'Tuning needs 1–100 iterations and 2–10 folds.'
        : !calibrationValid
          ? 'Calibration folds must be between 2 and 10.'
          : null
  const advancedChanged =
    testSize !== DEFAULT_SETTINGS.testSize ||
    seed !== DEFAULT_SETTINGS.seed ||
    cvFolds !== DEFAULT_SETTINGS.cvFolds ||
    tune !== DEFAULT_SETTINGS.tune ||
    tuneIterations !== DEFAULT_SETTINGS.tuneIterations ||
    tuneFolds !== DEFAULT_SETTINGS.tuneFolds ||
    classWeight !== DEFAULT_SETTINGS.classWeight ||
    calibration !== DEFAULT_SETTINGS.calibration ||
    calibrationFolds !== DEFAULT_SETTINGS.calibrationFolds ||
    maxSeconds !== DEFAULT_SETTINGS.maxSeconds ||
    Object.keys(overrides).length > 0
  const canTrain =
    engineReady &&
    Boolean(datasetPath) &&
    Boolean(target) &&
    Boolean(activeModel) &&
    !inspecting &&
    includedCount > 0 &&
    validationError === null

  const run = useCallback(async (): Promise<void> => {
    if (!datasetPath || !target) {
      setError('Choose a dataset and a target column first.')
      return
    }
    if (!activeModel) {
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
      const response = await window.leanml.train({
        datasetPath,
        target,
        model: activeModel,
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
          } ${primaryText}`,
          action: {
            label: 'View result',
            onClick: () =>
              document
                .getElementById('result-card')
                ?.scrollIntoView({ behavior: 'smooth', block: 'start' })
          }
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
    activeModel,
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
      await window.leanml.cancel()
    } catch (err) {
      setError(String(err))
    }
  }, [])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setShowHelp(false)
        return
      }
      if (
        (event.ctrlKey || event.metaKey) &&
        event.key === 'Enter' &&
        view === 'train' &&
        canTrain &&
        !running
      ) {
        event.preventDefault()
        void run()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [canTrain, run, running, view])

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
  const importance: FeatureImportance[] = [...importanceSource]
    .sort((left, right) =>
      importanceOrder === 'abs'
        ? Math.abs(right.importance) - Math.abs(left.importance)
        : right.importance - left.importance
    )
    .slice(0, 6)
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
  const tuningJson =
    tuningParams && Object.keys(tuningParams).length > 0
      ? JSON.stringify(tuningParams, null, 2)
      : null
  const tuningDefaults =
    tuning && tuning['defaultParams'] && typeof tuning['defaultParams'] === 'object'
      ? (tuning['defaultParams'] as Json)
      : null
  const tuningSpace =
    tuning && tuning['searchSpace'] && typeof tuning['searchSpace'] === 'object'
      ? (tuning['searchSpace'] as Json)
      : null
  const tuningCompare =
    tuningParams && Object.keys(tuningParams).length > 0
      ? Object.keys(tuningParams).map((key) => ({
          key,
          best: tuningParams[key],
          defaultValue: tuningDefaults?.[key]
        }))
      : []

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
  const confusion =
    metrics?.['confusionMatrix'] && typeof metrics['confusionMatrix'] === 'object'
      ? (metrics['confusionMatrix'] as { labels?: unknown[]; matrix?: unknown[] })
      : null
  const confusionLabels =
    confusion && Array.isArray(confusion.labels)
      ? confusion.labels.map((label) => String(label))
      : []
  const confusionMatrix =
    confusion && Array.isArray(confusion.matrix)
      ? (confusion.matrix as unknown[][]).map((line) =>
          Array.isArray(line) ? line.map((value) => asNumber(value) ?? 0) : []
        )
      : []
  const confusionMax = Math.max(
    1,
    ...confusionMatrix.flat().map((value) => (typeof value === 'number' ? value : 0))
  )
  const cvScores = Array.isArray(crossValidation?.['scores'])
    ? (crossValidation['scores'] as unknown[])
        .map((score) => asNumber(score))
        .filter((score): score is number => score !== null)
    : []
  const residualQuantiles =
    metrics?.['residualQuantiles'] && typeof metrics['residualQuantiles'] === 'object'
      ? (metrics['residualQuantiles'] as Json)
      : null
  const residualHistogram =
    metrics?.['residualHistogram'] && typeof metrics['residualHistogram'] === 'object'
      ? (metrics['residualHistogram'] as Json)
      : null
  const residualCounts = Array.isArray(residualHistogram?.['counts'])
    ? (residualHistogram!['counts'] as unknown[]).map((value) => asNumber(value) ?? 0)
    : []
  const residualBins = Array.isArray(residualHistogram?.['bins'])
    ? (residualHistogram!['bins'] as unknown[])
        .map((value) => asNumber(value))
        .filter((value): value is number => value !== null)
    : []
  const bundleDir =
    typeof artifacts?.['bundleDir'] === 'string' ? String(artifacts['bundleDir']) : null
  const reportPath =
    typeof artifacts?.['reportPath'] === 'string' ? String(artifacts['reportPath']) : null
  const droppedRequested = Array.isArray(resultFeatures?.['droppedRequested'])
    ? (resultFeatures['droppedRequested'] as string[])
    : []
  const resultTiming = asNumber(result?.['timingMs'])
  const resultSeed = asNumber(result?.['seed'])
  const tuningIterations = asNumber(tuning?.['iterations'])
  const tuningFolds = asNumber(tuning?.['folds'])
  const tuningScoring = typeof tuning?.['scoring'] === 'string' ? String(tuning['scoring']) : null
  const summaryText = useMemo(() => (result ? buildRunSummary(result) : ''), [result])

  const copySummary = useCallback(async (): Promise<void> => {
    if (!summaryText) {
      return
    }
    try {
      await window.leanml.copyText(summaryText)
      toast.success('Run summary copied')
    } catch (err) {
      toast.error('Copy failed', { description: String(err) })
    }
  }, [summaryText])

  const exportMetrics = useCallback(async (): Promise<void> => {
    if (!result) {
      return
    }
    try {
      const jobId = typeof result['jobId'] === 'string' ? result['jobId'] : 'run'
      const choice = await window.leanml.chooseSave({
        title: 'Export run metrics',
        defaultPath: `leanml-${jobId}.json`,
        filters: [{ name: 'JSON', extensions: ['json'] }]
      })
      if (choice.canceled || !choice.path) {
        return
      }
      const response = await window.leanml.saveText({
        path: choice.path,
        contents: buildMetricsExport(result)
      })
      if (response.ok) {
        toast.success('Metrics exported', { description: response.result.path })
      } else {
        toast.error('Export failed', { description: friendlyError(response.error) })
      }
    } catch (err) {
      toast.error('Export failed', { description: String(err) })
    }
  }, [result])

  const stage: 1 | 2 | 3 = result ? 3 : profile ? 2 : 1
  const progressFraction = progress
    ? Math.max(0, Math.min(1, progress.progress))
    : 0
  const etaMs =
    running && progress && progressFraction > 0.03 && progressFraction < 1
      ? (elapsed * (1 - progressFraction)) / progressFraction
      : null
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
                <span className="brand-name">LeanML</span>
                <span className="brand-sub">offline ml studio</span>
              </div>
            </div>
            <nav className="view-nav" role="tablist" aria-label="Workspace">
              {VIEW_TABS.map(({ id, label, hint, icon: Icon }, index) => (
                <button
                  key={id}
                  ref={(node) => {
                    navRefs.current[index] = node
                  }}
                  type="button"
                  role="tab"
                  className={`view-tab${view === id ? ' is-active' : ''}`}
                  onClick={() => setView(id)}
                  onKeyDown={(event) => handleNavKeyDown(event, index)}
                  aria-selected={view === id}
                  tabIndex={view === id ? 0 : -1}
                  title={hint}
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
              {running && (
                <div className="job-chip" role="status" aria-live="polite">
                  <LoaderCircle size={13} className="spin" />
                  <span className="job-chip-text">
                    {progress ? `${Math.round(progressFraction * 100)}%` : 'Starting…'}
                  </span>
                  <button
                    type="button"
                    className="icon-button job-chip-cancel"
                    title="Cancel training"
                    aria-label="Cancel training"
                    onClick={() => void cancel()}
                  >
                    <X size={12} />
                  </button>
                </div>
              )}
              <Tip label="Keyboard shortcuts">
                <button
                  type="button"
                  className={`icon-button help-button${showHelp ? ' is-active' : ''}`}
                  aria-label="Keyboard shortcuts"
                  aria-expanded={showHelp}
                  onClick={() => setShowHelp((value) => !value)}
                >
                  <Keyboard size={16} />
                </button>
              </Tip>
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

          {showHelp && (
            <div className="help-popover" role="dialog" aria-label="Keyboard shortcuts">
              <div className="help-head">
                <h3>
                  <HelpCircle size={15} /> Shortcuts
                </h3>
                <button
                  type="button"
                  className="icon-button"
                  aria-label="Close shortcuts"
                  onClick={() => setShowHelp(false)}
                >
                  <X size={14} />
                </button>
              </div>
              <dl className="help-list">
                <div>
                  <dt>Ctrl/⌘ + Enter</dt>
                  <dd>Train model (Train view)</dd>
                </div>
                <div>
                  <dt>Ctrl/⌘ + Enter</dt>
                  <dd>Run prediction (Predict view)</dd>
                </div>
                <div>
                  <dt>← → / Home / End</dt>
                  <dd>Move between views</dd>
                </div>
                <div>
                  <dt>Esc</dt>
                  <dd>Close this panel</dd>
                </div>
              </dl>
            </div>
          )}

          {!engineReady && state !== 'connecting…' && (
            <div className="status-banner" role="alert">
              <WifiOff size={15} />
              <span>Engine is {state}. Training and prediction are paused.</span>
              <button
                type="button"
                className="btn btn-soft"
                onClick={() => void restartEngine()}
              >
                <RotateCcw size={14} /> Restart engine
              </button>
            </div>
          )}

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
                  <Boxes size={13} /> {models.length || 6} models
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
              <h2 id="view-heading-train" tabIndex={-1}>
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
                          className={`is-${warning.severity}${
                            warning.column ? ' is-actionable' : ''
                          }`}
                        >
                          {warning.column ? (
                            <button
                              type="button"
                              className="warning-action"
                              title={`Show ${warning.column}`}
                              onClick={() => warning.column && focusColumn(warning.column)}
                            >
                              <strong>{warning.column}: </strong>
                              {warning.message}
                            </button>
                          ) : (
                            warning.message
                          )}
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
                            <caption className="sr-only">
                              Dataset preview, {preview.rows.length} of {profile.rows} rows
                            </caption>
                            <thead>
                              <tr>
                                {preview.columns.map((name) => {
                                  const meta = columnMeta.get(name)
                                  const isTarget = name === target
                                  const isExcluded = excluded.includes(name)
                                  return (
                                    <th
                                      key={name}
                                      data-column={name}
                                      className={`${isTarget ? 'is-target' : ''}${
                                        isExcluded ? ' is-excluded' : ''
                                      }${highlightColumn === name ? ' is-highlighted' : ''}`}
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
                                        }${highlightColumn === name ? ' is-highlighted' : ''}`}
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
                    {profile.classBalance && profile.classBalance.length > 0 && (
                      <ClassBalanceStrip entries={profile.classBalance} />
                    )}
                    <div className="feature-filter">
                      <input
                        className="text-input"
                        type="search"
                        placeholder="Filter columns…"
                        value={featureFilter}
                        onChange={(event) => setFeatureFilter(event.target.value)}
                        disabled={running}
                        aria-label="Filter feature columns"
                      />
                      {featureFilter.trim() && (
                        <span className="muted feature-filter-meta">
                          {visibleFeatureColumns.length} of {profile.columns.length} shown
                        </span>
                      )}
                    </div>
                    <div className="feature-list">
                      {visibleFeatureColumns.length === 0 && (
                        <p className="muted pane-empty">
                          No columns match “{featureFilter.trim()}”.
                        </p>
                      )}
                      {visibleFeatureColumns.map((column, index) => {
                        const isTarget = column.name === target
                        const isExcluded = excluded.includes(column.name)
                        const distribution = column.numeric
                          ? column.histogram?.counts
                          : column.topValues?.map((value) => value.count)
                        const statTitle = column.numeric
                          ? `${fixed(column.min)} – ${fixed(column.max)}, mean ${fixed(
                              column.mean
                            )}, ${column.unique} unique, ${column.missing} missing`
                          : `${column.unique} unique, ${column.missing} missing${
                              column.topValues && column.topValues.length > 0
                                ? `; top: ${column.topValues
                                    .slice(0, 3)
                                    .map((value) => `${value.value} (${value.count})`)
                                    .join(', ')}`
                                : ''
                            }`
                        return (
                          <motion.button
                            type="button"
                            key={column.name}
                            data-column={column.name}
                            style={{ animationDelay: `${index * 35}ms` }}
                            className={`feature-row${isTarget ? ' is-target' : ''}${
                              isExcluded ? ' is-excluded' : ''
                            }${highlightColumn === column.name ? ' is-highlighted' : ''}`}
                            onClick={() => toggleExcluded(column.name)}
                            disabled={isTarget || running}
                            aria-pressed={isTarget ? true : !isExcluded}
                            title={
                              isTarget
                                ? `Target columns cannot be excluded — ${statTitle}`
                                : `Toggle feature — ${statTitle}`
                            }
                            whileHover={isTarget || running ? undefined : { x: 3 }}
                            whileTap={isTarget || running ? undefined : { scale: 0.985 }}
                          >
                            <span
                              className={`type-dot ${column.numeric ? 'num' : 'cat'}`}
                            />
                            <span className="feature-name">{column.name}</span>
                            {distribution && distribution.length > 0 && (
                              <MiniBars
                                values={distribution}
                                label={
                                  column.numeric
                                    ? `Value distribution of ${column.name}`
                                    : `Top categories of ${column.name}`
                                }
                              />
                            )}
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
                  const selected = activeModel === id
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
                      <span className="model-chips">
                        <span className="model-chip">{meta.trait}</span>
                        {capabilityFlags.crossValidation && (
                          <span className="model-chip">CV</span>
                        )}
                        {capabilityFlags.tuning && <span className="model-chip">Tune</span>}
                        {capabilityFlags.calibration && effectiveTask === 'classification' && (
                          <span className="model-chip">Calib</span>
                        )}
                      </span>
                      {id === recommendedModel && (
                        <span className="model-badge">Recommended</span>
                      )}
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
                  {advancedChanged ? ' · changed' : ''}
                </span>
                {advancedChanged && (
                  <span className="changed-dot" title="Modified from defaults" />
                )}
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
                    <div className="advanced-head">
                      <span className="field-label">Advanced settings</span>
                      <button
                        type="button"
                        className="link-button"
                        onClick={resetAdvanced}
                        disabled={running || !advancedChanged}
                      >
                        <RotateCcw size={13} /> Reset to defaults
                      </button>
                    </div>
                    {validationError && (
                      <p className="error inline-error" role="alert">
                        <AlertTriangle size={14} /> {validationError}
                      </p>
                    )}
                    <div className="advanced-grid">
                      <label className="field">
                        <span
                          className="field-label"
                          title="Fraction of rows held out for evaluation. Larger splits give a more reliable estimate but leave fewer rows to train on."
                        >
                          Test split
                        </span>
                        <input
                          className="text-input"
                          type="number"
                          min={0.05}
                          max={0.5}
                          step={0.05}
                          value={testSize}
                          aria-invalid={!testSizeValid}
                          onChange={(event) => setTestSize(Number(event.target.value))}
                          disabled={running}
                        />
                        <span className={`field-hint${testSizeValid ? '' : ' is-error'}`}>
                          {testSizeValid
                            ? `${Math.round(testSize * 100)}% held out · ${Math.round(
                                (1 - testSize) * 100
                              )}% trained${
                                profile ? ` · ~${Math.round(profile.rows * testSize)} test rows` : ''
                              }`
                            : 'Enter a fraction between 0.05 and 0.5'}
                        </span>
                      </label>
                      <label className="field">
                        <span
                          className="field-label"
                          title="Seed for the train/test split and any cross-validation folds. Same data + seed reproduces the split."
                        >
                          Random seed
                        </span>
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
                        <span
                          className="field-label"
                          title="Extra k-fold cross-validation on the training split. More folds = steadier scores but more compute."
                        >
                          CV folds
                        </span>
                        <input
                          className="text-input"
                          type="number"
                          min={0}
                          max={10}
                          step={1}
                          value={cvFolds}
                          aria-invalid={!cvFoldsValid}
                          onChange={(event) => setCvFolds(Number(event.target.value))}
                          disabled={running || !capabilityFlags.crossValidation}
                        />
                        <span className={`field-hint${cvFoldsValid ? '' : ' is-error'}`}>
                          {!capabilityFlags.crossValidation
                            ? 'Not supported by this engine'
                            : !cvFoldsValid
                              ? 'Use 0 to disable, or 2–10 folds'
                              : cvFolds >= 2
                                ? `${cvFolds}-fold report`
                                : 'Off (0)'}
                        </span>
                      </label>
                      <label className="field">
                        <span
                          className="field-label"
                          title="Optional hard time budget. Training stops early and reports the best result so far."
                        >
                          Max seconds
                        </span>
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

                    <label
                      className="check-row"
                      title="Randomized hyperparameter search on the training split. Improves accuracy but can multiply training time."
                    >
                      <input
                        type="checkbox"
                        checked={tune}
                        onChange={(event) => setTune(event.target.checked)}
                        disabled={running || !capabilityFlags.tuning}
                      />
                      <span>
                        <strong>Tune hyperparameters</strong>
                        <span className="field-hint">
                          {capabilityFlags.tuning
                            ? 'Randomized search on the training split only'
                            : 'Not supported by this engine'}
                        </span>
                      </span>
                    </label>

                    {tune && capabilityFlags.tuning && (
                      <div className="advanced-grid">
                        <label className="field">
                          <span
                            className="field-label"
                            title="Number of candidate parameter settings sampled. More candidates cost more time."
                          >
                            Tune iterations
                          </span>
                          <input
                            className="text-input"
                            type="number"
                            min={1}
                            max={100}
                            step={1}
                            value={tuneIterations}
                            aria-invalid={!tuneValid}
                            onChange={(event) => setTuneIterations(Number(event.target.value))}
                            disabled={running}
                          />
                          <span className={`field-hint${tuneValid ? '' : ' is-error'}`}>
                            {tuneValid ? 'Randomized search budget' : 'Use 1–100 iterations'}
                          </span>
                        </label>
                        <label className="field">
                          <span
                            className="field-label"
                            title="Inner folds used to score each candidate. More folds = steadier selection but more compute."
                          >
                            Tune folds
                          </span>
                          <input
                            className="text-input"
                            type="number"
                            min={2}
                            max={10}
                            step={1}
                            value={tuneFolds}
                            aria-invalid={!tuneValid}
                            onChange={(event) => setTuneFolds(Number(event.target.value))}
                            disabled={running}
                          />
                          <span className={`field-hint${tuneValid ? '' : ' is-error'}`}>
                            {tuneValid ? 'Inner validation folds' : 'Use 2–10 folds'}
                          </span>
                        </label>
                      </div>
                    )}

                    {effectiveTask === 'classification' && (
                      <div className="advanced-grid">
                        <label className="field">
                          <span
                            className="field-label"
                            title="Balanced weights re-weight classes inversely to frequency. Helps recall on rare classes, may lower raw accuracy."
                          >
                            Class weight
                          </span>
                          <select
                            className="text-input"
                            value={classWeight}
                            onChange={(event) =>
                              setClassWeight(event.target.value as ClassWeight)
                            }
                            disabled={running || !capabilityFlags.classWeights}
                          >
                            <option value="none">None</option>
                            <option value="balanced">Balanced</option>
                          </select>
                          <span className="field-hint">
                            {capabilityFlags.classWeights
                              ? 'Compensate for class imbalance'
                              : 'Not supported by this engine'}
                          </span>
                        </label>
                        <label className="field">
                          <span
                            className="field-label"
                            title="Recalibrates predicted probabilities so they better reflect observed frequencies. Costs extra folds."
                          >
                            Calibration
                          </span>
                          <select
                            className="text-input"
                            value={calibration}
                            onChange={(event) =>
                              setCalibration(event.target.value as Calibration)
                            }
                            disabled={running || !capabilityFlags.calibration}
                          >
                            <option value="none">None</option>
                            <option value="sigmoid">Sigmoid</option>
                            <option value="isotonic">Isotonic</option>
                          </select>
                          <span className="field-hint">
                            {capabilityFlags.calibration
                              ? 'Recalibrate predicted probabilities'
                              : 'Not supported by this engine'}
                          </span>
                        </label>
                        {calibration !== 'none' && capabilityFlags.calibration && (
                          <label className="field">
                            <span className="field-label">Calibration folds</span>
                            <input
                              className="text-input"
                              type="number"
                              min={2}
                              max={10}
                              step={1}
                              value={calibrationFolds}
                              aria-invalid={!calibrationValid}
                              onChange={(event) => setCalibrationFolds(Number(event.target.value))}
                              disabled={running}
                            />
                            <span
                              className={`field-hint${calibrationValid ? '' : ' is-error'}`}
                            >
                              {calibrationValid ? 'Folds used to fit calibrator' : 'Use 2–10 folds'}
                            </span>
                          </label>
                        )}
                      </div>
                    )}

                    {featureColumns.length > 0 && capabilityFlags.columnOverrides && (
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
            {exportEnabled && exportDir && (
              <p className="muted export-files">
                Writes manifest.json, pipeline.joblib, predict.py, and report.html into the selected
                folder.
              </p>
            )}

            {validationError && (
              <p className="error inline-error" role="alert">
                <AlertTriangle size={14} /> {validationError}
              </p>
            )}

            <div className="actions">
              <button
                className="btn btn-primary"
                onClick={() => void run()}
                disabled={running || !canTrain}
                title={validationError ?? 'Train the selected model'}
              >
                {running ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
                {running ? 'Training…' : 'Train model'}
              </button>
              {running && (
                <button type="button" className="btn btn-danger" onClick={() => void cancel()}>
                  <X size={16} /> Cancel
                </button>
              )}
              <span className="muted shortcut-hint">
                <Keyboard size={13} /> Ctrl/⌘ + Enter
              </span>
            </div>

            {progress && (
              <div className="progress-block" aria-live="polite">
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
                  <span className="progress-elapsed">
                    {formatDuration(elapsed)}
                    {etaMs !== null ? ` · ~${formatDuration(Math.max(0, etaMs))} left` : ''}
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
                <ol className="phase-timeline" aria-label="training phases">
                  {TRAIN_PHASES.map((phase) => {
                    const done = progressFraction >= phase.at
                    const active = phase.key === progress.phase
                    return (
                      <li
                        key={phase.key}
                        className={`phase-chip${done ? ' is-done' : ''}${
                          active ? ' is-active' : ''
                        }`}
                      >
                        {done ? <Check size={11} /> : <span className="phase-dot" />}
                        {phase.label}
                      </li>
                    )
                  })}
                </ol>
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
                  role="alert"
                  aria-live="assertive"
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
                id="result-card"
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
                  {resultSeed !== null ? ` · seed ${resultSeed}` : ''}
                  {resultTiming !== null ? ` · ${formatDuration(resultTiming)}` : ''}
                </p>

                <details className="run-details">
                  <summary>
                    <span>
                      <Info size={14} /> Run details
                    </span>
                    <ChevronDown size={14} className="details-chevron" />
                  </summary>
                  <div className="run-details-body">
                    <div className="diag-grid">
                      <div className="diag-item">
                        <span className="diag-label">Job</span>
                        <strong className="diag-value">
                          {typeof result['jobId'] === 'string' ? result['jobId'] : '—'}
                          {typeof result['jobId'] === 'string' && (
                            <CopyButton value={result['jobId']} label="job id" />
                          )}
                        </strong>
                      </div>
                      <div className="diag-item">
                        <span className="diag-label">Model</span>
                        <strong className="diag-value">
                          {String(result['modelLabel'] ?? result['model'] ?? '—')}
                        </strong>
                      </div>
                      <div className="diag-item">
                        <span className="diag-label">Task</span>
                        <strong className="diag-value">{resultTask ?? '—'}</strong>
                      </div>
                      <div className="diag-item">
                        <span className="diag-label">Target</span>
                        <strong className="diag-value">{String(result['target'] ?? '—')}</strong>
                      </div>
                      {rows && (
                        <div className="diag-item">
                          <span className="diag-label">Rows</span>
                          <strong className="diag-value">
                            {String(rows['train'] ?? '—')} train · {String(rows['test'] ?? '—')} test
                          </strong>
                        </div>
                      )}
                      {resultSeed !== null && (
                        <div className="diag-item">
                          <span className="diag-label">Seed</span>
                          <strong className="diag-value">{resultSeed}</strong>
                        </div>
                      )}
                      {resultTiming !== null && (
                        <div className="diag-item">
                          <span className="diag-label">Timing</span>
                          <strong className="diag-value">{formatDuration(resultTiming)}</strong>
                        </div>
                      )}
                    </div>
                    {(typeof result['parquetPath'] === 'string' || datasetPath) && (
                      <div className="path-row">
                        <span className="muted path">
                          {typeof result['parquetPath'] === 'string'
                            ? result['parquetPath']
                            : datasetPath}
                        </span>
                      </div>
                    )}
                    <div className="actions">
                      <button type="button" className="btn btn-ghost" onClick={() => void copySummary()}>
                        <Copy size={15} /> Copy summary
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost"
                        onClick={() => void exportMetrics()}
                      >
                        <Download size={15} /> Export metrics JSON
                      </button>
                    </div>
                  </div>
                </details>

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
                    {residualCounts.length > 0 && (
                      <div className="residual-histogram">
                        <div
                          className="residual-bars"
                          role="img"
                          aria-label="Residual histogram"
                        >
                          {residualCounts.map((count, index) => {
                            const max = Math.max(1, ...residualCounts)
                            const low = residualBins[index]
                            const high = residualBins[index + 1]
                            return (
                              <span
                                key={index}
                                style={{ height: `${Math.max(6, (count / max) * 100)}%` }}
                                title={
                                  low !== undefined && high !== undefined
                                    ? `${fixed(low, 3)} … ${fixed(high, 3)}: ${count}`
                                    : `${count}`
                                }
                              />
                            )
                          })}
                        </div>
                        <div className="residual-axis">
                          <span>{fixed(residualBins[0], 3)}</span>
                          <span className="muted">residual</span>
                          <span>{fixed(residualBins[residualBins.length - 1], 3)}</span>
                        </div>
                      </div>
                    )}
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
                          <PathChart
                            points={rocPoints}
                            diagonal
                            xLabel="False positive rate"
                            yLabel="True positive rate"
                            summary={`ROC curve with ${rocPoints.length} points. AUC ${fixed(
                              metrics?.['rocAuc']
                            )}.`}
                          />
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
                          <PathChart
                            points={calibrationPoints}
                            diagonal
                            xLabel="Predicted probability"
                            yLabel="Observed frequency"
                            summary={`Calibration curve with ${calibrationPoints.length} bins comparing predicted probability to observed frequency.`}
                          />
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
                        <caption className="sr-only">
                          Per-class precision, recall, F1, and support
                        </caption>
                        <thead>
                          <tr>
                            <th scope="col">Class</th>
                            <th scope="col">Precision</th>
                            <th scope="col">Recall</th>
                            <th scope="col">F1</th>
                            <th scope="col">Support</th>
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

                {confusion && confusionMatrix.length > 0 && confusionLabels.length > 0 && (
                  <motion.div
                    className="confusion"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.11 }}
                  >
                    <h3 className="subhead">
                      <LayoutGrid size={14} /> Confusion matrix
                    </h3>
                    <div className="preview-scroll">
                      <table className="preview-table confusion-table">
                        <caption className="sr-only">
                          Confusion matrix: rows are actual classes, columns are predicted.
                        </caption>
                        <thead>
                          <tr>
                            <th scope="col">Actual \ Predicted</th>
                            {confusionLabels.map((label) => (
                              <th key={label} scope="col">
                                {label}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {confusionMatrix.map((line, rowIndex) => (
                            <tr key={confusionLabels[rowIndex] ?? rowIndex}>
                              <th scope="row">{confusionLabels[rowIndex] ?? rowIndex}</th>
                              {line.map((value, columnIndex) => {
                                const intensity =
                                  confusionMax > 0 ? Number(value) / confusionMax : 0
                                return (
                                  <td
                                    key={columnIndex}
                                    className={rowIndex === columnIndex ? 'is-correct' : ''}
                                    style={{
                                      background:
                                        intensity > 0
                                          ? `rgba(45, 212, 191, ${0.08 + intensity * 0.45})`
                                          : undefined
                                    }}
                                    title={`Actual ${confusionLabels[rowIndex]} → predicted ${
                                      confusionLabels[columnIndex]
                                    }: ${value}`}
                                  >
                                    {value}
                                  </td>
                                )
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <span className="confusion-legend">
                      <span className="swatch" /> darker = more rows · diagonal = correct
                    </span>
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
                      {tuning &&
                        (tuningIterations !== null ||
                          tuningFolds !== null ||
                          tuningScoring !== null) && (
                          <div className="diag-item">
                            <span className="diag-label">Search</span>
                            <strong className="diag-value">
                              {tuningIterations !== null
                                ? `${tuningIterations} configs`
                                : 'tuned'}
                              {tuningFolds !== null ? ` · ${tuningFolds}-fold` : ''}
                              {tuningScoring ? ` · ${tuningScoring}` : ''}
                            </strong>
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
                    {cvScores.length > 0 && (
                      <div className="cv-folds">
                        <span className="field-label">Per-fold scores</span>
                        <ol>
                          {cvScores.map((score, index) => (
                            <li key={index}>
                              <span>fold {index + 1}</span>
                              <strong>{score.toFixed(3)}</strong>
                            </li>
                          ))}
                        </ol>
                      </div>
                    )}
                    {tuningJson && (
                      <div className="param-block">
                        <div className="param-head">
                          <span className="field-label">Best parameters</span>
                          <CopyButton value={tuningJson} label="best parameters" />
                        </div>
                        <pre className="diag-params">{tuningJson}</pre>
                      </div>
                    )}
                    {tuningCompare.length > 0 && (
                      <div className="param-block">
                        <div className="param-head">
                          <span className="field-label">Best vs default</span>
                        </div>
                        <div className="tuning-compare">
                          <div className="tuning-compare-row is-head">
                            <span className="tuning-compare-key">param</span>
                            <span className="tuning-compare-value is-best">best</span>
                            <span className="tuning-compare-value is-default">default</span>
                          </div>
                          {tuningCompare.map((entry) => (
                            <div className="tuning-compare-row" key={entry.key}>
                              <span className="tuning-compare-key">
                                {paramLabel(entry.key)}
                              </span>
                              <span className="tuning-compare-value is-best">
                                {paramText(entry.best)}
                              </span>
                              <span className="tuning-compare-value is-default">
                                {entry.defaultValue === undefined
                                  ? '—'
                                  : paramText(entry.defaultValue)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                    {tuningSpace && Object.keys(tuningSpace).length > 0 && (
                      <div className="param-block">
                        <div className="param-head">
                          <span className="field-label">Search space</span>
                        </div>
                        <ul className="search-space">
                          {Object.entries(tuningSpace).map(([key, values]) => (
                            <li key={key}>
                              <span>{paramLabel(key)}</span>
                              <code>{paramText(values)}</code>
                            </li>
                          ))}
                        </ul>
                      </div>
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
                    <div className="importance-head">
                      <h3
                        className="subhead"
                        title={
                          hasPermutation
                            ? 'Permutation importance: drop in score when a feature is shuffled. Model-agnostic, costs extra compute.'
                            : 'Model-reported importance (impurity or coefficient magnitude).'
                        }
                      >
                        <ChartColumn size={14} />{' '}
                        {hasPermutation ? 'Permutation importance' : 'Top features'}
                      </h3>
                      <select
                        className="text-input compact-select"
                        value={importanceOrder}
                        onChange={(event) =>
                          setImportanceOrder(event.target.value as 'abs' | 'signed')
                        }
                        aria-label="Sort importance"
                      >
                        <option value="abs">Sort by magnitude</option>
                        <option value="signed">Sort by signed value</option>
                      </select>
                    </div>
                    {importance.map((entry, index) => (
                      <div
                        className={`importance-row${entry.importance < 0 ? ' is-negative' : ''}`}
                        key={entry.feature}
                      >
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
                          onClick={() => void window.leanml.openPath(reportPath)}
                        >
                          <FileText size={16} /> Open report
                        </button>
                      )}
                      {bundleDir && (
                        <button
                          type="button"
                          className="btn btn-ghost"
                          onClick={() => void window.leanml.openPath(bundleDir)}
                        >
                          <FolderOpen size={16} /> Open model folder
                        </button>
                      )}
                      {bundleDir && (
                        <button
                          type="button"
                          className="btn btn-soft"
                          onClick={() => openPredict(bundleDir)}
                        >
                          <Sparkles size={16} /> Predict with this model{' '}
                          <ArrowRight size={15} />
                        </button>
                      )}
                    </div>
                    {bundleDir && (
                      <div className="path-row">
                        <p className="muted path">{bundleDir}</p>
                        <CopyButton value={bundleDir} label="model path" />
                      </div>
                    )}
                  </motion.div>
                )}
              </motion.section>
            )}
          </AnimatePresence>
            </>
          ) : view === 'predict' ? (
            <PredictPanel initialBundle={predictBundle} engineReady={engineReady} />
          ) : (
            <HistoryPanel
              onTrainLike={(run) => void trainLike(run)}
              onOpenTrain={() => setView('train')}
            />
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


