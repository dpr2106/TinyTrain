import { asNumber } from './format'

export type HistoryRun = Record<string, unknown>
export type HistorySortKey = 'createdAt' | 'model' | 'metric' | 'timing'

export function metricValue(run: HistoryRun): number | null {
  const metrics = run['metrics']
  if (!metrics || typeof metrics !== 'object') {
    return null
  }
  const entries = metrics as Record<string, unknown>
  return run['task'] === 'regression'
    ? asNumber(entries['r2'])
    : asNumber(entries['accuracy'])
}

export function cvMean(run: HistoryRun): number | null {
  const cv = run['crossValidation']
  return cv && typeof cv === 'object' ? asNumber((cv as HistoryRun)['mean']) : null
}

export function brier(run: HistoryRun): number | null {
  const metrics = run['metrics']
  return metrics && typeof metrics === 'object'
    ? asNumber((metrics as HistoryRun)['brierScore'])
    : null
}

export function artifactPath(run: HistoryRun): string | null {
  const artifacts = run['artifacts']
  if (!artifacts || typeof artifacts !== 'object') {
    return null
  }
  const entries = artifacts as HistoryRun
  const bundle = entries['bundleDir'] ?? entries['modelPath'] ?? entries['reportPath']
  return typeof bundle === 'string' ? bundle : null
}

export function compareSortValues(
  left: HistoryRun,
  right: HistoryRun,
  key: HistorySortKey
): number {
  if (key === 'createdAt') {
    return String(left['createdAt'] ?? '').localeCompare(String(right['createdAt'] ?? ''))
  }
  if (key === 'model') {
    return String(left['modelLabel'] ?? left['model'] ?? '').localeCompare(
      String(right['modelLabel'] ?? right['model'] ?? '')
    )
  }
  if (key === 'metric') {
    return (metricValue(left) ?? -Infinity) - (metricValue(right) ?? -Infinity)
  }
  return (asNumber(left['timingMs']) ?? 0) - (asNumber(right['timingMs']) ?? 0)
}
