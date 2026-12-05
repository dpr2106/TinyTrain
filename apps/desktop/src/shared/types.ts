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

export interface TrainOptions {
  datasetPath: string
  target: string
  model: string
  task: Task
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

export interface PathChoice {
  canceled: boolean
  path?: string
}
