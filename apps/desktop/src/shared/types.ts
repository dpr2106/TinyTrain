import type {
  PredictionRequest,
  PredictionResult,
  TrainingRequest,
  TrainingResult
} from '@tinytrain/contracts'

export type Task = 'auto' | 'classification' | 'regression'

export type TrainRequestParams = TrainingRequest
export type PredictRequestParams = PredictionRequest
export type TrainingResultPayload = TrainingResult
export type PredictionResultPayload = PredictionResult

export type InferredTask = 'classification' | 'regression'

export interface Histogram {
  bins: number[]
  counts: number[]
}

export interface ValueCount {
  value: string
  count: number
}

export interface DatasetColumn {
  name: string
  dtype: string
  numeric: boolean
  missing: number
  unique: number
  inferredTask: InferredTask | null
  min?: number | null
  max?: number | null
  mean?: number | null
  histogram?: Histogram | null
  topValues?: ValueCount[]
}

export interface DataWarning {
  code: string
  column?: string | null
  severity: 'info' | 'warning'
  message: string
}

export interface DatasetProfile {
  rows: number
  columnCount: number
  columns: DatasetColumn[]
  suggestedTarget: string | null
  inferredTaskByTarget: Record<string, InferredTask>
  missingCells: number
  numericColumns: number
  categoricalColumns: number
  classBalanceColumn?: string | null
  classBalance?: ValueCount[] | null
  parquetPath: string
  warnings?: DataWarning[]
}

export type PreviewCell = string | number | boolean | null

export interface DatasetPreview {
  columns: string[]
  rows: Array<Record<string, PreviewCell>>
  truncated: boolean
}

export type ColumnKind = 'numeric' | 'categorical' | 'ignore'

export interface ColumnOverride {
  rename?: string
  type?: ColumnKind
}

export interface TrainOptions {
  datasetPath: string
  target: string
  model: string
  task: Task
  dropColumns?: string[]
  exportDir?: string
  testSize?: number
  seed?: number
  cvFolds?: number
  tune?: boolean
  tuneIterations?: number
  tuneFolds?: number
  columns?: Record<string, ColumnOverride>
  classWeight?: 'none' | 'balanced'
  calibration?: 'none' | 'sigmoid' | 'isotonic'
  calibrationFolds?: number
  maxSeconds?: number
}

export interface PredictOptions {
  artifactPath: string
  datasetPath: string
  outputPath?: string
  previewLimit?: number
  columns?: Record<string, ColumnOverride>
}

export type PredictResponse =
  | { ok: true; result: PredictionResultPayload }
  | { ok: false; error: EngineErrorInfo }

export interface EngineErrorInfo {
  message: string
  code?: number
  kind?: string
}

export type TrainResponse =
  | { ok: true; result: Record<string, unknown> }
  | { ok: false; error: EngineErrorInfo }

export type InspectResponse =
  | { ok: true; profile: DatasetProfile }
  | { ok: false; error: EngineErrorInfo }

export type PreviewResponse =
  | { ok: true; preview: DatasetPreview }
  | { ok: false; error: EngineErrorInfo }

export interface PathChoice {
  canceled: boolean
  path?: string
}

export interface SaveDialogOptions {
  title?: string
  defaultPath?: string
  filters?: Array<{ name: string; extensions: string[] }>
}

export interface SaveTextOptions {
  path: string
  contents: string
}

export type SaveTextResponse =
  | { ok: true; result: { path: string } }
  | { ok: false; error: EngineErrorInfo }

export interface HistoryFilters {
  task?: 'classification' | 'regression'
  model?: string
  jobId?: string
  since?: string
  before?: string
}

export interface HistoryListOptions extends HistoryFilters {
  limit?: number
  offset?: number
}

export interface HistoryDeleteOptions {
  id?: number
  jobId?: string
}

export interface HistoryExportOptions extends HistoryFilters {
  path: string
  format?: 'json' | 'csv'
  limit?: number
}

export interface HistoryListResult {
  runs: Array<Record<string, unknown>>
  total: number
  limit: number
  offset: number
}

export type HistoryListResponse =
  | { ok: true; result: HistoryListResult }
  | { ok: false; error: EngineErrorInfo }

export type HistoryDeleteResponse =
  | { ok: true; result: { deleted: number } }
  | { ok: false; error: EngineErrorInfo }

export type HistoryExportResponse =
  | { ok: true; result: { path: string; count: number } }
  | { ok: false; error: EngineErrorInfo }

export interface BundleManifest {
  bundleFormatVersion?: string
  bundleSha256?: string
  engineVersion?: string
  createdAt?: string
  task?: string
  model?: string
  modelLabel?: string
  target?: string | null
  seed?: number
  labels?: string[]
  featureColumns?: string[]
  classWeight?: string
  calibration?: Record<string, unknown> | null
}

export type BundleManifestResponse =
  | { ok: true; manifest: BundleManifest }
  | { ok: false; error: EngineErrorInfo }

export type EngineRestartResponse =
  | { ok: true; handshake?: Record<string, unknown> }
  | { ok: false; error: EngineErrorInfo }
