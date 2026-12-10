import { asNumber, fixed, formatDuration, pct } from './format'

type Json = Record<string, unknown>

const EXPORT_KEYS = [
  'jobId',
  'task',
  'model',
  'modelLabel',
  'target',
  'parquetPath',
  'rows',
  'features',
  'metrics',
  'crossValidation',
  'tuning',
  'classWeight',
  'calibration',
  'columnOverrides',
  'labels',
  'featureImportance',
  'permutationImportance',
  'timingMs',
  'artifacts'
] as const

function text(value: unknown, fallback = '—'): string {
  if (value === null || value === undefined || value === '') {
    return fallback
  }
  return String(value)
}

function metricLines(result: Json): string[] {
  const metrics = result['metrics']
  if (!metrics || typeof metrics !== 'object') {
    return []
  }
  const entries = metrics as Json
  const isRegression = result['task'] === 'regression'
  const lines: string[] = []
  if (isRegression) {
    const pairs: Array<[string, unknown, boolean]> = [
      ['R²', entries['r2'], false],
      ['RMSE', entries['rmse'], false],
      ['MAE', entries['mae'], false],
      ['MAPE', entries['mape'], true]
    ]
    for (const [label, value, percent] of pairs) {
      if (asNumber(value) !== null) {
        lines.push(`${label}: ${percent ? pct(value) : fixed(value)}`)
      }
    }
  } else {
    const pairs: Array<[string, unknown]> = [
      ['Accuracy', entries['accuracy']],
      ['Balanced accuracy', entries['balancedAccuracy']],
      ['Macro F1', entries['f1Macro']],
      ['ROC AUC', entries['rocAuc']],
      ['Brier score', entries['brierScore']]
    ]
    for (const [label, value] of pairs) {
      if (asNumber(value) !== null) {
        lines.push(`${label}: ${pct(value)}`)
      }
    }
  }
  return lines
}

export function buildRunSummary(result: Json): string {
  const lines: string[] = ['TinyTrain run summary']
  lines.push(`Job: ${text(result['jobId'])}`)
  lines.push(`Model: ${text(result['modelLabel'] ?? result['model'])}`)
  lines.push(`Task: ${text(result['task'])}`)
  lines.push(`Target: ${text(result['target'])}`)

  const rows = result['rows']
  if (rows && typeof rows === 'object') {
    const entries = rows as Json
    const total = asNumber(entries['total'])
    const train = asNumber(entries['train'])
    const test = asNumber(entries['test'])
    if (total !== null || train !== null || test !== null) {
      lines.push(
        `Rows: ${text(total)} total · ${text(train)} train · ${text(test)} test`
      )
    }
  }

  const seed = asNumber(result['seed'])
  if (seed !== null) {
    lines.push(`Seed: ${seed}`)
  }

  const timing = asNumber(result['timingMs'])
  if (timing !== null) {
    lines.push(`Timing: ${formatDuration(timing)}`)
  }

  const metrics = metricLines(result)
  if (metrics.length > 0) {
    lines.push('', 'Metrics')
    lines.push(...metrics)
  }

  const cv = result['crossValidation']
  if (cv && typeof cv === 'object') {
    const entries = cv as Json
    const mean = asNumber(entries['mean'])
    const std = asNumber(entries['std'])
    const folds = asNumber(entries['folds'])
    if (mean !== null) {
      lines.push(
        '',
        `Cross-validation${folds ? ` (${folds}-fold)` : ''}: ${mean.toFixed(3)}${
          std !== null ? ` ± ${std.toFixed(3)}` : ''
        }`
      )
    }
  }

  const tuning = result['tuning']
  if (tuning && typeof tuning === 'object') {
    const entries = tuning as Json
    const best = asNumber(entries['bestScore'])
    const params = entries['bestParams']
    lines.push('', 'Tuning')
    if (best !== null) {
      lines.push(`Best score: ${best.toFixed(3)}`)
    }
    if (params && typeof params === 'object') {
      lines.push(`Best params: ${JSON.stringify(params)}`)
    }
  }

  const artifacts = result['artifacts']
  if (artifacts && typeof artifacts === 'object') {
    const entries = artifacts as Json
    if (typeof entries['bundleDir'] === 'string') {
      lines.push('', `Bundle: ${entries['bundleDir']}`)
    }
    if (typeof entries['reportPath'] === 'string') {
      lines.push(`Report: ${entries['reportPath']}`)
    }
  }

  return lines.join('\n')
}

export function buildMetricsExport(result: Json): string {
  const payload: Json = {}
  for (const key of EXPORT_KEYS) {
    if (key in result) {
      payload[key] = result[key]
    }
  }
  return JSON.stringify(payload, null, 2)
}
