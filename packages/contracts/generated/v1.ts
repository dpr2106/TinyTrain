// Generated from packages/contracts/schemas/v1 by scripts/generate-contracts.mjs.
// Do not edit by hand. Run: pnpm generate:contracts
export interface DatasetPreview {
  columns: string[]
  rows: ({
    [key: string]: string | number | boolean | null
  })[]
  truncated: boolean
}

export interface DatasetProfile {
  rows: number
  columnCount: number
  columns: ({
    name: string
    dtype: string
    numeric: boolean
    missing: number
    unique: number
    inferredTask: "classification" | "regression" | null
    min?: number | null
    max?: number | null
    mean?: number | null
    histogram?: {
      bins: number[]
      counts: number[]
    } | null
    topValues?: ({
      value: string
      count: number
    })[]
  })[]
  suggestedTarget: string | null
  inferredTaskByTarget: {
    [key: string]: "classification" | "regression"
  }
  missingCells: number
  numericColumns: number
  categoricalColumns: number
  classBalanceColumn?: string | null
  classBalance?: ({
    value: string
    count: number
  })[] | null
  parquetPath: string
  warnings?: ({
    code: string
    column?: string | null
    severity: "info" | "warning"
    message: string
  })[]
}

export interface ProtocolError {
  code: number
  message: string
  data: {
    kind: string
    retriable?: boolean
    detail?: Record<string, unknown>
  }
}

export interface HandshakeResult {
  protocolVersion: string
  engineVersion: string
  capabilities: {
    cancellation?: boolean
    crossValidation?: boolean
    tuning?: boolean
    prediction?: boolean
    calibration?: boolean
    classWeights?: boolean
    columnOverrides?: boolean
    history?: boolean
    tasks: ("classification" | "regression")[]
    models: string[]
    exportFormats: string[]
  }
}

export interface PredictionRequest {
  jobId: string
  artifactPath: string
  dataset: {
    path: string
  }
  output?: {
    path?: string
    dir?: string
  }
  columns?: {
    [key: string]: {
      rename?: string
      type?: "numeric" | "categorical" | "ignore"
    }
  }
  cacheDir?: string
  previewLimit?: number
}

export interface PredictionResult {
  jobId: string
  task: "classification" | "regression"
  target?: string | null
  rows: number
  featureColumns: string[]
  labels?: string[]
  preview: ({
    [key: string]: unknown
  })[]
  truncated?: boolean
  outputPath?: string | null
  parquetPath?: string
  warnings?: ({
    code: string
    column?: string | null
    severity: "info" | "warning"
    message: string
  })[]
  [key: string]: unknown
}

export interface ProgressEvent {
  jobId: string
  seq: number
  phase: "validating" | "loading" | "preprocessing" | "fitting" | "tuning" | "cross_validation" | "evaluating" | "writing" | "done"
  progress: number
  message?: string
}

export interface TrainingRequest {
  jobId: string
  dataset: {
    path: string
    target: string
    task?: "classification" | "regression" | "auto"
  }
  model: string
  dropColumns?: string[]
  cacheDir?: string
  output?: {
    dir?: string
  }
  split?: {
    testSize?: number
    seed?: number
  }
  crossValidation?: {
    folds?: number
  }
  tuning?: {
    enabled?: boolean
    iterations?: number
    folds?: number
  }
  columns?: {
    [key: string]: {
      rename?: string
      type?: "numeric" | "categorical" | "ignore"
    }
  }
  classWeight?: "none" | "balanced"
  calibration?: {
    method?: "none" | "sigmoid" | "isotonic"
    folds?: number
  }
  options?: {
    maxSeconds?: number
  }
}

export interface TrainingResult {
  jobId: string
  task: "classification" | "regression"
  model: string
  modelLabel?: string
  target: string
  parquetPath?: string
  artifacts?: {
    bundleDir: string
    modelPath: string
    manifestPath: string
    metricsPath?: string
    reportPath: string
    predictScript: string
    requirementsPath: string
    [key: string]: unknown
  }
  rows: {
    total: number
    used?: number
    train: number
    test: number
    droppedMissingTarget?: number
  }
  features?: {
    numeric?: string[]
    categorical?: string[]
    droppedConstant?: string[]
    droppedRequested?: string[]
  }
  metrics: Record<string, unknown>
  crossValidation?: {
    folds?: number
    scoring?: string
    scores?: number[]
    mean?: number
    std?: number
    [key: string]: unknown
  } | null
  tuning?: {
    strategy?: string
    iterations?: number
    folds?: number
    scoring?: string
    bestScore?: number
    bestParams?: Record<string, unknown>
    defaultParams?: Record<string, unknown>
    searchSpace?: Record<string, unknown>
    [key: string]: unknown
  } | null
  classWeight?: "none" | "balanced"
  calibration?: {
    method?: "sigmoid" | "isotonic"
    folds?: number
  } | null
  columnOverrides?: {
    renamed?: Record<string, unknown>
    typed?: Record<string, unknown>
    ignored?: string[]
    [key: string]: unknown
  }
  labels?: string[]
  featureImportance?: ({
    feature: string
    importance: number
  })[] | null
  permutationImportance?: ({
    feature: string
    importance: number
    std: number
  })[] | null
  timingMs?: number
  [key: string]: unknown
}
