export type Task = 'auto' | 'classification' | 'regression'

export interface TrainOptions {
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

export interface DirectoryChoice {
  canceled: boolean
  path?: string
}
