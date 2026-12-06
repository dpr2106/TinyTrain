export type Task = 'auto' | 'classification' | 'regression'

export type InferredTask = 'classification' | 'regression'

export interface DatasetColumn {
  name: string
  dtype: string
  numeric: boolean
  missing: number
  unique: number
  inferredTask: InferredTask | null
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
  parquetPath: string
}

export type PreviewCell = string | number | boolean | null

export interface DatasetPreview {
  columns: string[]
  rows: Array<Record<string, PreviewCell>>
  truncated: boolean
}

export interface TrainOptions {
  datasetPath: string
  target: string
  model: string
  task: Task
  dropColumns?: string[]
  exportDir?: string
}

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
